[CmdletBinding()]
param([switch]$RequireVulkan)

$ErrorActionPreference = "Stop"

$bootstrapPath = Join-Path (Split-Path -Parent $PSScriptRoot) "scripts\bootstrap.ps1"
$tokens = $null
$parseErrors = $null
$bootstrapAst = [System.Management.Automation.Language.Parser]::ParseFile(
    $bootstrapPath,
    [ref]$tokens,
    [ref]$parseErrors
)
if ($parseErrors.Count -gt 0) {
    throw "bootstrap.ps1 has PowerShell parse errors: $($parseErrors -join '; ')"
}

foreach ($functionName in @(
    "Test-VulkanRuntimeAvailable",
    "Get-CudaWheelTag",
    "Select-LlamaBackend",
    "Convert-CudaVersionToWheelTag",
    "Test-Cuda124RuntimeAvailable",
    "Get-LlamaBackendFromDirectory",
    "Test-LlamaVersionSupported",
    "Test-LlamaServerSupported",
    "Install-LlamaServer"
)) {
    $functionAst = $bootstrapAst.Find(
        {
            param($node)
            $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
                $node.Name -eq $functionName
        },
        $true
    )
    if (-not $functionAst) {
        throw "Could not locate $functionName in bootstrap.ps1."
    }
    Invoke-Expression $functionAst.Extent.Text
}

function Assert-Equal {
    param($Expected, $Actual, [string]$Description)
    if ($Expected -ne $Actual) {
        throw "$Description`: expected '$Expected', got '$Actual'."
    }
}

Assert-Equal "cuda" (Select-LlamaBackend -CudaRuntimeAvailable $true -VulkanRuntimeAvailable $true) "CUDA precedence"
Assert-Equal "vulkan" (Select-LlamaBackend -CudaRuntimeAvailable $false -VulkanRuntimeAvailable $true) "Vulkan fallback"
Assert-Equal "cpu" (Select-LlamaBackend -CudaRuntimeAvailable $false -VulkanRuntimeAvailable $false) "CPU fallback"
Assert-Equal $false (Test-Cuda124RuntimeAvailable "cu123") "CUDA 12.3 rejection"
Assert-Equal $false (Test-Cuda124RuntimeAvailable "cu118") "Legacy CUDA rejection"
Assert-Equal $true (Test-Cuda124RuntimeAvailable "cu124") "CUDA 12.4 acceptance"
Assert-Equal $true (Test-Cuda124RuntimeAvailable "cu132") "CUDA 13.x acceptance"
Assert-Equal "cu123" (Convert-CudaVersionToWheelTag "| CUDA Version : 12.3 |") "CUDA Version parsing"
Assert-Equal "cu132" (Convert-CudaVersionToWheelTag "| CUDA UMD Version : 13.3 |") "CUDA UMD Version parsing"
Assert-Equal $null (Convert-CudaVersionToWheelTag "nvidia-smi reported no runtime version") "Missing CUDA version"
Assert-Equal $false (Test-LlamaVersionSupported "version: 10173 (e9fa0781f)") "Old legacy build"
Assert-Equal $false (Test-LlamaVersionSupported "version: 13096 (abcdef)") "Build below minimum"
Assert-Equal $true (Test-LlamaVersionSupported "version: 13097 (abcdef)") "Minimum legacy build"
Assert-Equal $true (Test-LlamaVersionSupported "version: 0.5.0-dev (build 13097, commit abcdef)") "Semantic version with build"
Assert-Equal $false (Test-LlamaVersionSupported "version: 1.0.0 (build 10173, commit abcdef)") "Semantic version with old build"
Assert-Equal $false (Test-LlamaVersionSupported "version: 1.0.0") "Semantic version without build"
Assert-Equal $false (Test-LlamaVersionSupported "unrecognized 99999") "Unknown version"
Assert-Equal $false (Test-LlamaServerSupported -ServerExe (Join-Path $env:TEMP 'nonexistent-llama-server.exe')) "Failed version probe"

$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvidiaSmi) {
    $hostNvidiaSmiOutput = (& $nvidiaSmi.Source 2>$null | Out-String)
    $hostCudaTag = Convert-CudaVersionToWheelTag $hostNvidiaSmiOutput
    if ($hostNvidiaSmiOutput -match "CUDA\s+(UMD\s+)?Version\s*:") {
        if (-not $hostCudaTag) {
            throw "Could not parse this host's nvidia-smi CUDA version output."
        }
        Assert-Equal $hostCudaTag (Get-CudaWheelTag) "Host CUDA tag"
        if (Test-Cuda124RuntimeAvailable $hostCudaTag) {
            Assert-Equal "cuda" (Select-LlamaBackend -CudaRuntimeAvailable $true -VulkanRuntimeAvailable $true) "Host CUDA backend priority"
        }
        Write-Host "Host nvidia-smi CUDA runtime tag detected: $hostCudaTag"
    }
}

$tempParent = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd([IO.Path]::DirectorySeparatorChar)
$tempRoot = Join-Path $tempParent ("realtime-translator-backend-test-" + [guid]::NewGuid().ToString("N"))
if ([IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($tempRoot)) -ne $tempParent) {
    throw "Refusing to use a test directory outside the system temporary directory."
}

try {
    New-Item -ItemType Directory -Path $tempRoot | Out-Null
    $probe = Join-Path $tempRoot "llama-version.cmd"
    [IO.File]::WriteAllLines($probe, @('@echo off', 'echo version: 1.1.1-dev (build 13097, commit abcdef) 1>&2', 'exit /b 0'))
    Assert-Equal $true (Test-LlamaServerSupported -ServerExe $probe) "Version on native stderr"

    $fakeWindowsDir = Join-Path $tempRoot "fake-windows"
    $fakeSystem32 = Join-Path $fakeWindowsDir "System32"
    New-Item -ItemType Directory -Path $fakeSystem32 | Out-Null
    Assert-Equal $false (Test-VulkanRuntimeAvailable -WindowsDirectory $fakeWindowsDir) "Vulkan loader absent"
    [IO.File]::WriteAllText((Join-Path $fakeSystem32 "vulkan-1.dll"), "")
    $fakeVulkanAvailable = Test-VulkanRuntimeAvailable -WindowsDirectory $fakeWindowsDir
    Assert-Equal $true $fakeVulkanAvailable "Vulkan loader without registry or CLI"
    Assert-Equal "vulkan" (Select-LlamaBackend -CudaRuntimeAvailable $false -VulkanRuntimeAvailable $fakeVulkanAvailable) "Loader-only Vulkan selection"

    $serverExe = Join-Path $tempRoot "llama-server.exe"
    [IO.File]::WriteAllBytes($serverExe, [byte[]]@())
    $markerPath = Join-Path $tempRoot "runtime-backend.txt"

    [IO.File]::WriteAllText($markerPath, "cpu", [Text.Encoding]::ASCII)
    Assert-Equal "cpu" (Get-LlamaBackendFromDirectory -BinDir $tempRoot) "CPU marker detection"

    [IO.File]::WriteAllText((Join-Path $tempRoot "ggml-vulkan.dll"), "")
    Assert-Equal "mixed" (Get-LlamaBackendFromDirectory -BinDir $tempRoot) "Stale DLL/marker conflict"
    [IO.File]::WriteAllText($markerPath, "vulkan", [Text.Encoding]::ASCII)
    Assert-Equal "vulkan" (Get-LlamaBackendFromDirectory -BinDir $tempRoot) "Vulkan DLL detection"

    [IO.File]::WriteAllText((Join-Path $tempRoot "ggml-cuda.dll"), "")
    Assert-Equal "mixed" (Get-LlamaBackendFromDirectory -BinDir $tempRoot) "Mixed DLL detection"

    Remove-Item -LiteralPath (Join-Path $tempRoot "ggml-cuda.dll") -Force
    Remove-Item -LiteralPath (Join-Path $tempRoot "ggml-vulkan.dll") -Force
    Remove-Item -LiteralPath $markerPath -Force
    Assert-Equal "cpu" (Get-LlamaBackendFromDirectory -BinDir $tempRoot) "Legacy CPU detection"

    $AppDir = Join-Path $tempRoot 'app'
    $installedBin = Join-Path $AppDir 'bin\llama.cpp'
    New-Item -ItemType Directory -Path $installedBin -Force | Out-Null
    [IO.File]::WriteAllText((Join-Path $installedBin 'llama-server.exe'), '')
    function Test-LlamaServerSupported { param($ServerExe) return $script:mockSupported }
    function Invoke-RestMethod { throw 'release lookup reached' }
    $script:mockSupported = $true
    Install-LlamaServer -Backend cpu
    Assert-Equal 'cpu' ([IO.File]::ReadAllText((Join-Path $installedBin 'runtime-backend.txt'))) 'Supported runtime reused'
    $script:mockSupported = $false
    $lookupReached = $false
    try { Install-LlamaServer -Backend cpu }
    catch {
        if ($_.Exception.Message -ne 'release lookup reached') { throw }
        $lookupReached = $true
    }
    Assert-Equal $true $lookupReached 'Unsupported matching backend requests upgrade'
    Assert-Equal $true (Test-Path -LiteralPath (Join-Path $installedBin 'llama-server.exe')) 'Existing runtime retained on lookup failure'
}
finally {
    if (Test-Path -LiteralPath $tempRoot) {
        Remove-Item -LiteralPath $tempRoot -Recurse -Force
    }
}

$hostHasVulkan = Test-VulkanRuntimeAvailable
if (-not $hostHasVulkan -and $RequireVulkan) {
    throw "The host Vulkan loader/ICD probe did not detect an available hardware Vulkan runtime."
}
if ($hostHasVulkan) {
    Write-Host "Host Vulkan runtime detected."
}
else {
    Write-Host "Host Vulkan runtime not detected; CPU fallback remains valid."
}

Write-Host "Bootstrap backend tests passed."

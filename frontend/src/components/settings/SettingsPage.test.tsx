import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { AppConfig, Capabilities, PromptState } from '../../types'
import SettingsPage from './SettingsPage'
import * as client from '../../api/client'

vi.mock('../../api/client', () => ({
  applyPreset: vi.fn(),
  deletePrompt: vi.fn(),
  getCapabilities: vi.fn(),
  getAudioDevices: vi.fn(),
  getConfig: vi.fn(),
  getModelStatus: vi.fn(),
  getPresets: vi.fn(),
  getPrompts: vi.fn(),
  previewOverlayConfig: vi.fn(),
  saveConfig: vi.fn(),
  savePrompts: vi.fn(),
  resetPrompt: vi.fn(),
  getHealth: vi.fn(),
  resetConfigSection: vi.fn(),
}))

const config = {
  language: 'en',
  log_level: 'INFO',
  stt: {
    sherpa_model_id: 'auto',
    sherpa_onnx_provider: 'cpu',
    process_interval_s: 2,
    max_phrase_s: 10,
  },
  translation: {
    model_path: 'models/translate_gemma4_sub-E4B-Q4_K_XL.gguf',
    device: 'gpu',
    n_gpu_layers: -1,
    mtp_enabled: true,
    mtp_model_path: 'auto',
    mtp_n: 1,
    llama_server_path: 'bin/llama-server.exe',
    n_ctx: 1024,
    n_batch: 256,
    context_subtitles: 3,
    target_language: 'Russian',
    prompt_preset: 'en_to_ru',
  },
  audio: {
    capture_mode: 'browser_tab',
    device_name: 'CABLE Output',
    input_gain: 1,
    dfn2: {},
  },
  overlay: {
    enabled: true,
    mode: 'browser',
    opacity: 0.82,
    font_size: 23,
    source_font_size: 15,
    show_source: true,
  },
} satisfies AppConfig

const prompts = {
  active: 'en_to_ru',
  factory_ids: ['en_to_ru'],
  presets: {
    en_to_ru: {
      name: 'English to Russian',
      source_language: 'en',
      target_language: 'Russian',
      template: 'Translate.',
    },
  },
} satisfies PromptState

const capabilities = {
  languages: [
    { value: 'en', label: 'English (en)' },
    { value: 'ru', label: 'Russian (ru)' },
  ],
  source_languages: ['en'],
  target_languages: ['ru'],
  stt_models: [
    { value: 'parakeet-en', label: 'Parakeet English', languages: ['en'], installed: false },
  ],
  stt_defaults: { en: 'parakeet-en' },
  stt_providers: [{ value: 'cpu', label: 'CPU (Recommended)' }],
  translation_models: [
    {
      value: 'models/translate_gemma4_sub-E4B-Q4_K_XL.gguf',
      label: 'Translate Gemma Sub E4B Q4 (better)',
      languages: ['en', 'ru'],
    },
    {
      value: 'models/translate_gemma4_sub-E2B-Q4_K_XL.gguf',
      label: 'Translate Gemma Sub E2B Q4 (faster)',
      languages: ['en', 'ru'],
    },
  ],
} satisfies Capabilities

describe('SettingsPage', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.mocked(client.getConfig).mockResolvedValue(structuredClone(config))
    vi.mocked(client.getPresets).mockResolvedValue([])
    vi.mocked(client.getPrompts).mockResolvedValue(structuredClone(prompts))
    vi.mocked(client.getAudioDevices).mockResolvedValue([])
    vi.mocked(client.getModelStatus).mockResolvedValue({
      stt: { path: 'stt', exists: true },
      translation: { path: 'llm', exists: true },
    })
    vi.mocked(client.getCapabilities).mockResolvedValue(structuredClone(capabilities))
    vi.mocked(client.previewOverlayConfig).mockResolvedValue({ ok: true })
    vi.mocked(client.savePrompts).mockImplementation(async value => structuredClone(value))
    vi.mocked(client.saveConfig).mockImplementation(async value => ({
      ...structuredClone(value),
      _hash: 'saved',
    }))
    vi.mocked(client.getHealth).mockResolvedValue({ ok: true, checks: [] })
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('switches prompt editors without materializing inherited PLaMo values or losing the Gemma template', async () => {
    const template = 'STYLE: friendly.\ngender: female.\nspeaker gender: masculine.\nOther instructions.'
    const plamo = { value: 'models/translate-plamo-3-sub-0.8b-Q4_K_M.gguf', label: 'PLaMo', family: 'plamo', languages: ['en', 'ru'] }
    vi.mocked(client.getCapabilities).mockResolvedValue({ ...structuredClone(capabilities), translation_models: [...capabilities.translation_models, plamo] })
    vi.mocked(client.getPrompts).mockResolvedValue({ ...structuredClone(prompts), presets: { en_to_ru: { ...prompts.presets.en_to_ru, template, plamo_gender: '' } } })
    render(<SettingsPage />)
    expect(await screen.findByLabelText('System prompt')).toHaveValue(template)
    fireEvent.click(screen.getByRole('button', { name: /Translation model:/ }))
    fireEvent.click(screen.getByRole('option', { name: /PLaMo/ }))
    expect(screen.getByRole('button', { name: 'Style: Friendly' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Speaker gender: None' })).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: 'Edit current' }))
    fireEvent.click(screen.getByRole('button', { name: 'Speaker gender: None' }))
    fireEvent.click(screen.getByRole('option', { name: 'Female' }))
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(client.savePrompts).toHaveBeenCalledTimes(1))
    const saved = vi.mocked(client.savePrompts).mock.calls[0][0].presets.en_to_ru
    expect(saved).toMatchObject({ template, plamo_gender: 'female' })
    expect(saved).not.toHaveProperty('plamo_style')
    fireEvent.click(await screen.findByRole('button', { name: 'Edit current' }))
    fireEvent.click(screen.getByRole('button', { name: 'Style: Friendly' }))
    fireEvent.click(screen.getByRole('option', { name: 'None' }))
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(client.savePrompts).toHaveBeenCalledTimes(2))
    expect(vi.mocked(client.savePrompts).mock.calls[1][0].presets.en_to_ru)
      .toMatchObject({ template, plamo_style: '', plamo_gender: 'female' })
    fireEvent.click(screen.getByRole('button', { name: /Translation model:/ }))
    fireEvent.click(screen.getByRole('option', { name: /Translate Gemma Sub E4B/ }))
    expect(screen.getByLabelText('System prompt')).toHaveValue(template)
  })

  function configureGranitePrompts() {
    vi.mocked(client.getPrompts).mockResolvedValue({
      ...structuredClone(prompts),
      presets: {
        ...structuredClone(prompts.presets),
        ja_to_ru: { ...prompts.presets.en_to_ru, name: 'Japanese to Russian', source_language: 'ja' },
        en_alternative: { ...prompts.presets.en_to_ru, name: 'Alt English', template: 'Translate concisely.' },
      },
    })
    vi.mocked(client.getCapabilities).mockResolvedValue({
      ...structuredClone(capabilities),
      languages: [...capabilities.languages, { value: 'ja', label: 'Japanese (ja)' }],
      source_languages: ['en', 'ja'],
      stt_models: [
        ...capabilities.stt_models,
        { value: 'parakeet-ja', label: 'Parakeet Japanese', languages: ['ja'], installed: true },
        {
          value: 'native-granite-turboctc-q8_0',
          label: 'Granite Speech TurboCTC (alternative)',
          languages: ['en', 'ja'],
          backend: 'transcribe_cpp',
          devices: ['cpu'],
          visible: true,
        },
      ],
      stt_defaults: { en: 'parakeet-en', ja: 'parakeet-ja' },
      translation_models: capabilities.translation_models.map(model => ({
        ...model, languages: [...model.languages, 'ja'],
      })),
    })
    vi.mocked(client.getConfig).mockResolvedValue({
      ...structuredClone(config),
      translation: { ...config.translation, model_path: capabilities.translation_models[1].value },
    })
  }

  async function selectGranite() {
    fireEvent.click(await screen.findByRole('button', { name: 'ASR model: Auto (Parakeet English)' }))
    fireEvent.click(screen.getByRole('option', { name: /Granite Speech TurboCTC/ }))
    await waitFor(() => expect(client.saveConfig).toHaveBeenCalledTimes(1), { timeout: 1500 })
    expect(vi.mocked(client.saveConfig).mock.calls[0][0].stt.sherpa_model_id).toBe('native-granite-turboctc-q8_0')
  }

  it.each([
    ['Translation preset', 'Japanese to Russian', 'ja_to_ru', 'ja'],
    ['Preset', 'Alt English (English to Russian)', 'en_alternative', 'en'],
  ])('resets compatible Granite to auto when switching %s to %s', async (selector, option, preset, source) => {
    configureGranitePrompts()
    render(<SettingsPage />)
    await selectGranite()

    fireEvent.click(screen.getByRole('button', { name: `${selector}: English to Russian` }))
    fireEvent.click(screen.getByRole('option', { name: option }))

    await waitFor(() => expect(client.saveConfig).toHaveBeenCalledTimes(2), { timeout: 1500 })
    const saved = vi.mocked(client.saveConfig).mock.calls.at(-1)![0]
    expect(saved.translation.prompt_preset).toBe(preset)
    expect(saved.language).toBe(source)
    expect(saved.stt.sherpa_model_id).toBe('auto')
    expect(saved.translation.model_path).toBe(capabilities.translation_models[1].value)
  })

  it('resets compatible Granite to auto when editing the source language within a preset', async () => {
    configureGranitePrompts()
    render(<SettingsPage />)
    await selectGranite()

    fireEvent.click(screen.getByRole('button', { name: 'Edit current' }))
    fireEvent.click(screen.getByRole('button', { name: 'Prompt source: English (en)' }))
    fireEvent.click(screen.getByRole('option', { name: 'Japanese (ja)' }))

    await waitFor(() => expect(client.saveConfig).toHaveBeenCalledTimes(2), { timeout: 1500 })
    const saved = vi.mocked(client.saveConfig).mock.calls.at(-1)![0]
    expect(saved.translation.prompt_preset).toBe('en_to_ru')
    expect(saved.language).toBe('ja')
    expect(saved.stt.sherpa_model_id).toBe('auto')
    expect(saved.translation.model_path).toBe(capabilities.translation_models[1].value)
  })

  it('preserves manual Granite after same-source prompt text edits and saves', async () => {
    configureGranitePrompts()
    render(<SettingsPage />)
    await selectGranite()

    fireEvent.click(screen.getByRole('button', { name: 'Edit current' }))
    fireEvent.change(screen.getByLabelText('System prompt'), { target: { value: 'Use a concise translation style.' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(client.savePrompts).toHaveBeenCalledTimes(1))
    expect(vi.mocked(client.savePrompts).mock.calls[0][0].presets.en_to_ru.template).toBe('Use a concise translation style.')
    expect(screen.getByRole('button', { name: 'ASR model: Granite Speech TurboCTC (alternative)' })).toBeInTheDocument()

    fireEvent.change(screen.getByLabelText('Subtitle font size'), { target: { value: '30' } })
    await waitFor(() => expect(client.saveConfig).toHaveBeenCalledTimes(2), { timeout: 1500 })
    const saved = vi.mocked(client.saveConfig).mock.calls.at(-1)![0]
    expect(saved.stt.sherpa_model_id).toBe('native-granite-turboctc-q8_0')
    expect(saved.translation.prompt_preset).toBe('en_to_ru')
    expect(saved.language).toBe('en')
  })

  it('preserves saved Granite on page load without autosaving', async () => {
    configureGranitePrompts()
    vi.mocked(client.getConfig).mockResolvedValue({
      ...structuredClone(config),
      stt: { ...config.stt, sherpa_model_id: 'native-granite-turboctc-q8_0' },
    })
    render(<SettingsPage />)

    expect(await screen.findByRole('button', { name: 'ASR model: Granite Speech TurboCTC (alternative)' })).toBeInTheDocument()
    await new Promise(resolve => window.setTimeout(resolve, 550))
    expect(client.saveConfig).not.toHaveBeenCalled()
  })

  it('loads settings and autosaves a font change with matching source size', async () => {
    render(<SettingsPage />)
    expect(screen.queryByLabelText('Audio source')).not.toBeInTheDocument()
    const input = await screen.findByLabelText('Subtitle font size')

    fireEvent.change(input, { target: { value: '30' } })

    await waitFor(() => expect(client.saveConfig).toHaveBeenCalledTimes(1), {
      timeout: 1500,
    })
    const saved = vi.mocked(client.saveConfig).mock.calls[0][0]
    expect(saved.overlay.font_size).toBe(30)
    expect(saved.overlay.source_font_size).toBe(20)
  })

  it('offers a compatible ASR model before it has been downloaded', async () => {
    render(<SettingsPage />)

    expect(await screen.findByRole('button', { name: 'ASR model: Parakeet English' })).toBeInTheDocument()
  })

  it('shows E4B as the default translation model with inline quality labels', async () => {
    render(<SettingsPage />)

    const selector = await screen.findByRole('button', {
      name: 'Translation model: Translate Gemma Sub E4B Q4 (better)',
    })
    fireEvent.click(selector)

    expect(screen.getByRole('option', {
      name: 'Translate Gemma Sub E2B Q4 (faster)',
    })).toBeInTheDocument()
    expect(within(selector.parentElement!).queryByText('Recommended')).not.toBeInTheDocument()
  })

  it('previews overlay changes before the autosave delay', async () => {
    render(<SettingsPage />)
    const checkbox = await screen.findByRole('checkbox', { name: 'Show previous line' })

    fireEvent.click(checkbox)

    await waitFor(() => expect(client.previewOverlayConfig).toHaveBeenCalledWith(
      expect.objectContaining({ show_source: false }),
    ))
  })

  it('shows custom model and device values instead of silently replacing them', async () => {
    vi.mocked(client.getConfig).mockResolvedValue({
      ...structuredClone(config),
      stt: { ...config.stt, sherpa_onnx_provider: 'directml' },
      translation: {
        ...config.translation,
        model_path: 'D:\\models\\private.gguf',
      },
    })

    render(<SettingsPage />)

    const model = await screen.findByRole('button', { name: 'Translation model: Custom' })
    const provider = screen.getByRole('button', { name: 'ASR device: Custom' })
    expect(model.parentElement).toHaveTextContent('private.gguf')
    expect(provider.parentElement).toHaveTextContent('directml')
  })

  it('normalizes a saved CUDA STT device to CPU when CUDA is unavailable', async () => {
    vi.mocked(client.getConfig).mockResolvedValue({
      ...structuredClone(config),
      stt: { ...config.stt, sherpa_onnx_provider: 'cuda' },
    })

    render(<SettingsPage />)

    expect(await screen.findByRole('button', { name: 'ASR device: CPU (Recommended)' })).toBeInTheDocument()
    await waitFor(() => expect(client.saveConfig).toHaveBeenCalledTimes(1), {
      timeout: 1500,
    })
    expect(vi.mocked(client.saveConfig).mock.calls[0][0].stt.sherpa_onnx_provider).toBe('cpu')
  })

  it('keeps CUDA available when reported by STT capabilities', async () => {
    vi.mocked(client.getConfig).mockResolvedValue({
      ...structuredClone(config),
      stt: { ...config.stt, sherpa_onnx_provider: 'cuda' },
    })
    vi.mocked(client.getCapabilities).mockResolvedValue({
      ...structuredClone(capabilities),
      stt_providers: [
        ...capabilities.stt_providers,
        { value: 'cuda', label: 'GPU (CUDA)' },
      ],
    })

    render(<SettingsPage />)

    const provider = await screen.findByRole('button', { name: 'ASR device: GPU (CUDA)' })
    fireEvent.click(provider)
    expect(screen.getByRole('option', { name: 'GPU (CUDA)' })).toBeInTheDocument()
    expect(client.saveConfig).not.toHaveBeenCalled()
  })

  it('shows the provider-specific auto default when that legacy model is hidden', async () => {
    const legacyCudaModel = {
      value: 'legacy-sherpa-en',
      label: 'Legacy Sherpa English',
      languages: ['en'],
      backend: 'sherpa',
      devices: ['cpu', 'cuda'],
      visible: false,
    }
    vi.mocked(client.getConfig).mockResolvedValue({
      ...structuredClone(config),
      stt: { ...config.stt, sherpa_onnx_provider: 'cuda' },
    })
    vi.mocked(client.getCapabilities).mockResolvedValue({
      ...structuredClone(capabilities),
      stt_models: [...capabilities.stt_models, legacyCudaModel],
      stt_defaults_by_provider: {
        cpu: { en: 'parakeet-en' },
        cuda: { en: legacyCudaModel.value },
      },
      stt_providers: [
        ...capabilities.stt_providers,
        { value: 'cuda', label: 'GPU (CUDA)' },
      ],
    })

    render(<SettingsPage />)

    expect(await screen.findByRole('button', {
      name: 'ASR model: Auto (Legacy Sherpa English)',
    })).toBeInTheDocument()
    expect(client.saveConfig).not.toHaveBeenCalled()
  })

  it('preserves a saved native model and CUDA provider on page load without autosaving', async () => {
    const nativeModel = {
      value: 'native-parakeet-ultra-q8_0',
      label: 'European languages - Parakeet Ultra (better)',
      languages: ['en'],
      backend: 'transcribe_cpp',
      devices: ['cpu'],
      visible: true,
      ready: false,
      weights_installed: false,
      runtime_available: true,
      downloadable: true,
    }
    vi.mocked(client.getConfig).mockResolvedValue({
      ...structuredClone(config),
      stt: {
        ...config.stt,
        sherpa_model_id: nativeModel.value,
        sherpa_onnx_provider: 'cuda',
      },
    })
    vi.mocked(client.getCapabilities).mockResolvedValue({
      ...structuredClone(capabilities),
      stt_models: [...capabilities.stt_models, nativeModel],
      stt_providers: [
        ...capabilities.stt_providers,
        { value: 'cuda', label: 'GPU (CUDA)' },
      ],
    })

    render(<SettingsPage />)

    expect(await screen.findByRole('button', {
      name: 'ASR model: European languages - Parakeet Ultra (better)',
    })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'ASR device: Custom' })).toBeInTheDocument()
    await new Promise(resolve => window.setTimeout(resolve, 550))

    expect(client.saveConfig).not.toHaveBeenCalled()
  })

  it('coerces to CPU and saves only after the user selects a CPU-only native model', async () => {
    const nativeModel = {
      value: 'native-parakeet-ultra-q8_0',
      label: 'European languages - Parakeet Ultra (better)',
      languages: ['en'],
      backend: 'transcribe_cpp',
      devices: ['cpu'],
      visible: true,
      ready: false,
      weights_installed: false,
      runtime_available: true,
      downloadable: true,
    }
    vi.mocked(client.getConfig).mockResolvedValue({
      ...structuredClone(config),
      stt: { ...config.stt, sherpa_onnx_provider: 'cuda' },
    })
    vi.mocked(client.getCapabilities).mockResolvedValue({
      ...structuredClone(capabilities),
      stt_models: [...capabilities.stt_models, nativeModel],
      stt_providers: [
        ...capabilities.stt_providers,
        { value: 'cuda', label: 'GPU (CUDA)' },
      ],
    })

    render(<SettingsPage />)

    fireEvent.click(await screen.findByRole('button', {
      name: 'ASR model: Auto (Parakeet English)',
    }))
    fireEvent.click(screen.getByRole('option', {
      name: /European languages - Parakeet Ultra \(better\)/,
    }))

    expect(await screen.findByRole('button', {
      name: 'ASR device: CPU (Recommended)',
    })).toBeInTheDocument()
    await waitFor(() => expect(client.saveConfig).toHaveBeenCalledTimes(1), {
      timeout: 1500,
    })
    const saved = vi.mocked(client.saveConfig).mock.calls[0][0]
    expect(saved.stt.sherpa_model_id).toBe(nativeModel.value)
    expect(saved.stt.sherpa_onnx_provider).toBe('cpu')
  })

  it('coerces to CPU after a user changes language to a CPU-only auto default', async () => {
    const senseVoice = {
      value: 'native-sensevoice-small-q8_0',
      label: 'SenseVoice Small',
      languages: ['ko'],
      backend: 'transcribe_cpp',
      devices: ['cpu'],
      visible: true,
      downloadable: true,
    }
    vi.mocked(client.getConfig).mockResolvedValue({
      ...structuredClone(config),
      stt: { ...config.stt, sherpa_onnx_provider: 'cuda' },
    })
    vi.mocked(client.getCapabilities).mockResolvedValue({
      ...structuredClone(capabilities),
      languages: [
        ...capabilities.languages,
        { value: 'ko', label: 'Korean (ko)' },
      ],
      source_languages: ['en', 'ko'],
      stt_models: [...capabilities.stt_models, senseVoice],
      stt_defaults_by_provider: {
        cpu: { en: 'parakeet-en', ko: senseVoice.value },
        cuda: { en: 'legacy-sherpa-en' },
      },
      stt_providers: [
        ...capabilities.stt_providers,
        { value: 'cuda', label: 'GPU (CUDA)' },
      ],
    })

    render(<SettingsPage />)
    fireEvent.click(await screen.findByRole('button', { name: 'Edit current' }))
    fireEvent.click(screen.getByRole('button', { name: 'Prompt source: English (en)' }))
    fireEvent.click(screen.getByRole('option', { name: 'Korean (ko)' }))

    expect(await screen.findByRole('button', {
      name: 'ASR device: CPU (Recommended)',
    })).toBeInTheDocument()
    await waitFor(() => expect(client.saveConfig).toHaveBeenCalled(), { timeout: 1500 })
    const saved = vi.mocked(client.saveConfig).mock.calls.at(-1)?.[0]
    expect(saved?.language).toBe('ko')
    expect(saved?.stt.sherpa_model_id).toBe('auto')
    expect(saved?.stt.sherpa_onnx_provider).toBe('cpu')
  })

  it('reports a missing native runtime even when weights are still pending', async () => {
    const nativeModel = {
      value: 'native-parakeet-ultra-q8_0',
      label: 'European languages - Parakeet Ultra (better)',
      languages: ['en'],
      backend: 'transcribe_cpp',
      devices: ['cpu'],
      visible: true,
      ready: false,
      weights_installed: false,
      runtime_available: false,
      downloadable: true,
    }
    vi.mocked(client.getConfig).mockResolvedValue({
      ...structuredClone(config),
      stt: { ...config.stt, sherpa_model_id: nativeModel.value },
    })
    vi.mocked(client.getCapabilities).mockResolvedValue({
      ...structuredClone(capabilities),
      stt_models: [...capabilities.stt_models, nativeModel],
    })

    render(<SettingsPage />)

    expect(await screen.findByRole('status')).toHaveTextContent(
      'The native runtime DLL is missing, so this model cannot start even after its weights are downloaded.',
    )
    expect(screen.getByText('STT runtime missing · LLM found')).toBeInTheDocument()
  })

  it('persists a newly created prompt immediately without entering edit mode', async () => {
    render(<SettingsPage />)
    await screen.findByText('Prompts')
    vi.mocked(client.saveConfig).mockClear()

    fireEvent.click(screen.getByRole('button', { name: 'Create' }))
    fireEvent.click(screen.getByRole('checkbox', { name: 'Use custom name' }))
    fireEvent.change(screen.getByLabelText('Custom name'), {
      target: { value: 'Random' },
    })
    fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Create' }))

    await waitFor(() => expect(client.savePrompts).toHaveBeenCalledTimes(1))
    const saved = vi.mocked(client.savePrompts).mock.calls[0][0]
    expect(saved.active).toBe('custom_random')
    expect(saved.presets.custom_random.name).toBe('Random')
    expect(screen.queryByRole('button', { name: 'Save' })).not.toBeInTheDocument()
    await waitFor(() => expect(client.saveConfig).toHaveBeenCalledTimes(1), {
      timeout: 1500,
    })
  })

  it('repairs a runtime config that references a missing prompt preset', async () => {
    vi.mocked(client.getConfig).mockResolvedValue({
      ...structuredClone(config),
      language: 'ja',
      translation: {
        ...config.translation,
        prompt_preset: 'custom_missing',
        target_language: 'Russian',
      },
    })

    render(<SettingsPage />)

    await waitFor(() => expect(client.saveConfig).toHaveBeenCalledTimes(1), {
      timeout: 1500,
    })
    const repaired = vi.mocked(client.saveConfig).mock.calls[0][0]
    expect(repaired.translation.prompt_preset).toBe('en_to_ru')
    expect(repaired.language).toBe('en')
    expect(repaired.translation.target_language).toBe('Russian')
  })
})

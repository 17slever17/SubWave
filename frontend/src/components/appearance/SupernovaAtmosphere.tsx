import { useEffect, useRef } from 'react'

const SHAPES = [
  [
    ['spark', 'translate(45 150) rotate(10) scale(.7)'],
    ['loop', 'translate(830 215) rotate(14) scale(.8)'],
    ['orbit', 'translate(55 600) scale(.8)'],
    ['heart', 'translate(925 715) rotate(12) scale(.8)'],
  ],
  [
    ['orbit', 'translate(125 82) rotate(-13) scale(.9)'],
    ['crescent', 'translate(965 105) rotate(16) scale(.95)'],
    ['diamond', 'translate(18 445) rotate(-9) scale(.9)'],
    ['loop', 'translate(870 555) rotate(25)'],
    ['spark', 'translate(115 745) rotate(20) scale(.8)'],
  ],
  [
    ['star', 'translate(902 324) rotate(18) scale(1.13)'],
    ['heart', 'translate(95 295) rotate(-17) scale(.78)'],
    ['crescent', 'translate(36 693) rotate(-24) scale(.9)'],
    ['orbit', 'translate(981 766) rotate(14) scale(1.08)'],
  ],
] as const

function roundedSdf(x: number, y: number, w: number, h: number, r: number) {
  const dx = Math.abs(x - w / 2) - (w / 2 - r)
  const dy = Math.abs(y - h / 2) - (h / 2 - r)
  return Math.hypot(Math.max(dx, 0), Math.max(dy, 0)) + Math.min(Math.max(dx, dy), 0) - r
}

/** Independent optical displacement map: rounded rim, Snell refraction, neutral centre. */
function buildMap(w: number, h: number, r: number) {
  const bevel = Math.min(11, Math.max(2, r))
  const eta = 1 / 1.5
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext('2d')
  if (!ctx) return null
  const pixels = ctx.createImageData(w, h)
  const rgba = pixels.data
  const vectors: [number, number, number][] = []
  let extent = 1
  for (let j = 0; j < w * h; j++) {
    rgba[j * 4] = rgba[j * 4 + 1] = 128
    rgba[j * 4 + 3] = 255
  }
  const edge = Math.ceil(Math.max(r, bevel)) + 1
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (x >= edge && x < w - edge && y >= edge && y < h - edge) continue
      const px = x + .5, py = y + .5
      const d = roundedSdf(px, py, w, h, r)
      if (d < -bevel) continue
      const z = Math.max(0, bevel + Math.min(d, 0)) / bevel
      let nx = (roundedSdf(px + 1, py, w, h, r) - d) * z
      let ny = (roundedSdf(px, py + 1, w, h, r) - d) * z
      let nz = Math.sqrt(Math.max(0, 1 - z * z))
      const len = Math.hypot(nx, ny, nz) || 1
      nx /= len
      ny /= len
      nz /= len
      const alpha = eta * nz - Math.sqrt(Math.max(0, 1 - eta * eta * (1 - nz * nz)))
      const depth = Math.sqrt(Math.max(0, bevel * bevel - (bevel + Math.min(d, 0)) ** 2)) + 8 * bevel
      const travel = depth / (eta - alpha * nz) * .75
      const sx = Math.max(.5, Math.min(w - .5, px + nx * alpha * travel)) - px
      const sy = Math.max(.5, Math.min(h - .5, py + ny * alpha * travel)) - py
      vectors.push([4 * (y * w + x), sx, sy])
      extent = Math.max(extent, Math.abs(sx), Math.abs(sy))
    }
  }
  const scale = Math.ceil(2 * extent + 2)
  for (const [i, x, y] of vectors) {
    rgba[i] = Math.round(255 * (.5 + x / scale))
    rgba[i + 1] = Math.round(255 * (.5 + y / scale))
  }
  ctx.putImageData(pixels, 0, 0)
  return { url: canvas.toDataURL('image/png'), scale }
}

function GlassFilter({ id, softness, strength }: { id: string; softness: number; strength: number }) {
  return (
    <filter id={id} x="-60%" y="-60%" width="220%" height="220%" colorInterpolationFilters="sRGB">
      <feGaussianBlur in="SourceAlpha" stdDeviation="1.7" result="normal" />
      <feSpecularLighting in="normal" surfaceScale="3.2" specularConstant="2.1" specularExponent="70" lightingColor="#fff" result="key">
        <feDistantLight azimuth="225" elevation="38" />
      </feSpecularLighting>
      <feComposite in="key" in2="SourceAlpha" operator="in" result="top" />
      <feSpecularLighting in="normal" surfaceScale="3.2" specularConstant=".85" specularExponent="26" lightingColor="#fff" result="back">
        <feDistantLight azimuth="45" elevation="28" />
      </feSpecularLighting>
      <feGaussianBlur in="back" stdDeviation=".35" result="softBack" />
      <feComposite in="softBack" in2="SourceAlpha" operator="in" result="rawBack" />
      <feColorMatrix in="rawBack" type="matrix" values="1 0 0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 .36 0" result="reflection" />
      <feMorphology in="SourceAlpha" operator="erode" radius=".7" result="inner" />
      <feComposite in="SourceAlpha" in2="inner" operator="out" result="wall" />
      <feFlood floodColor="#eef2f7" floodOpacity=".14" result="rimColor" />
      <feComposite in="rimColor" in2="wall" operator="in" result="rim" />
      <feFlood floodColor="#eef2f7" floodOpacity=".035" result="glassColor" />
      <feComposite in="glassColor" in2="SourceAlpha" operator="in" result="body" />
      <feGaussianBlur in="SourceAlpha" stdDeviation="1.8" result="shadowBlur" />
      <feOffset in="shadowBlur" dx="1" dy="2.4" result="shadowOffset" />
      <feFlood floodColor="#000" floodOpacity=".25" result="shadowColor" />
      <feComposite in="shadowColor" in2="shadowOffset" operator="in" result="shadow" />
      <feMerge result="surface"><feMergeNode in="shadow" /><feMergeNode in="body" /><feMergeNode in="rim" /><feMergeNode in="reflection" /><feMergeNode in="top" /></feMerge>
      <feGaussianBlur in="surface" stdDeviation={softness} result="softSurface" />
      <feComponentTransfer in="softSurface"><feFuncA type="linear" slope={strength} /></feComponentTransfer>
    </filter>
  )
}

export default function SupernovaAtmosphere({ page }: { page: "control" | "settings" }) {
  const root = useRef<HTMLDivElement>(null)
  const filter = useRef<SVGFilterElement>(null)
  const image = useRef<SVGFEImageElement>(null)
  const displacement = useRef<SVGFEDisplacementMapElement>(null)
  const controlDefs = useRef<SVGDefsElement>(null)

  useEffect(() => {
    const header = document.querySelector<HTMLElement>('.topbar')
    const lens = filter.current
    const mapImage = image.current
    const mapDisplace = displacement.current
    const reduced = window.matchMedia('(prefers-reduced-transparency: reduce), (prefers-contrast: more)')
    const capable = CSS.supports('backdrop-filter', 'blur(1px) url("#probe")') && /Chrome\//.test(navigator.userAgent)
    if (!header || !lens || !mapImage || !mapDisplace || !capable || !('ResizeObserver' in window)) return
    let sizeKey = ''
    let timer: ReturnType<typeof setTimeout> | undefined
    const update = () => {
      if (reduced.matches) {
        header.style.removeProperty('--liquid-lens')
        sizeKey = ''
        return
      }
      const w = Math.round(header.clientWidth), h = Math.round(header.clientHeight)
      if (w < 4 || h < 4) return
      const r = Math.min(w / 2, h / 2, parseFloat(getComputedStyle(header).borderTopLeftRadius) || 0)
      const key = w + 'x' + h + 'r' + r
      if (sizeKey === key) return
      const map = buildMap(w, h, r)
      if (!map) return
      sizeKey = key
      for (const n of [lens, mapImage]) {
        n.setAttribute('x', '0')
        n.setAttribute('y', '0')
        n.setAttribute('width', String(w))
        n.setAttribute('height', String(h))
      }
      mapImage.setAttribute('href', map.url)
      mapDisplace.setAttribute('scale', String(map.scale))
      header.style.setProperty('--liquid-lens', 'url(#rt-liquid-header)')
    }
    const observer = new ResizeObserver(() => {
      clearTimeout(timer)
      timer = setTimeout(update, 140)
    })
    observer.observe(header)
    reduced.addEventListener('change', update)
    update()
    return () => {
      clearTimeout(timer)
      observer.disconnect()
      reduced.removeEventListener('change', update)
      header.style.removeProperty('--liquid-lens')
    }
  }, [])

  // Small, separately sized optical lenses on the four runtime controls.
  // The workspace itself stays transmissive so their backdrop can sample the wallpaper.
  useEffect(() => {
    const defs = controlDefs.current
    if (page !== 'control' || !defs || !('ResizeObserver' in window) ||
        !CSS.supports('backdrop-filter', 'blur(1px) url("#probe")') || !/Chrome\//.test(navigator.userAgent)) return
    const buttons = [...document.querySelectorAll<HTMLElement>('.control-actions .btn')]
    const reduced = window.matchMedia('(prefers-reduced-transparency: reduce), (prefers-contrast: more)')
    const ns = 'http://www.w3.org/2000/svg'
    const entries = buttons.map((button, index) => {
      const lens = document.createElementNS(ns, 'filter')
      const img = document.createElementNS(ns, 'feImage')
      const map = document.createElementNS(ns, 'feDisplacementMap')
      const id = 'rt-liquid-control-' + index
      lens.setAttribute('id', id)
      lens.setAttribute('filterUnits', 'userSpaceOnUse')
      lens.setAttribute('primitiveUnits', 'userSpaceOnUse')
      lens.setAttribute('color-interpolation-filters', 'sRGB')
      img.setAttribute('preserveAspectRatio', 'none')
      img.setAttribute('result', 'refraction-map')
      map.setAttribute('in', 'SourceGraphic')
      map.setAttribute('in2', 'refraction-map')
      map.setAttribute('xChannelSelector', 'R')
      map.setAttribute('yChannelSelector', 'G')
      lens.append(img, map)
      defs.append(lens)
      let key = ''
      const update = () => {
        if (reduced.matches) {
          button.style.removeProperty('--button-lens')
          key = ''
          return
        }
        const w = button.clientWidth, h = button.clientHeight
        if (w < 4 || h < 4) return
        const next = w + 'x' + h
        if (next === key) return
        const optics = buildMap(w, h, Math.min(w, h) / 2)
        if (!optics) return
        key = next
        for (const n of [lens, img]) {
          n.setAttribute('x', '0')
          n.setAttribute('y', '0')
          n.setAttribute('width', String(w))
          n.setAttribute('height', String(h))
        }
        img.setAttribute('href', optics.url)
        map.setAttribute('scale', String(Math.round(optics.scale * .58)))
        button.style.setProperty('--button-lens', 'url(#' + id + ')')
      }
      return { button, lens, update }
    })
    let timer: ReturnType<typeof setTimeout> | undefined
    const updateAll = () => entries.forEach(entry => entry.update())
    const observer = new ResizeObserver(() => {
      clearTimeout(timer)
      timer = setTimeout(updateAll, 140)
    })
    entries.forEach(entry => observer.observe(entry.button))
    reduced.addEventListener('change', updateAll)
    updateAll()
    return () => {
      clearTimeout(timer)
      observer.disconnect()
      reduced.removeEventListener('change', updateAll)
      entries.forEach(({ button, lens }) => {
        button.style.removeProperty('--button-lens')
        lens.remove()
      })
    }
  }, [page])

  useEffect(() => {
    const layers = [...(root.current?.querySelectorAll<SVGSVGElement>('.supernova-depth') ?? [])]
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)')
    const fine = window.matchMedia('(hover: hover) and (pointer: fine)')
    const amounts = [5.5, 12, 22]
    let x = 0, y = 0, tx = 0, ty = 0, frameId = 0, lastFrame = 0
    const frame = (now: number) => {
      // Time-based easing: the float feels equally slow at 60 and 180 Hz.
      const dt = lastFrame ? Math.min(64, Math.max(0, now - lastFrame)) : 1000 / 60
      lastFrame = now
      const ease = 1 - Math.exp(-dt / 400)
      x += (tx - x) * ease
      y += (ty - y) * ease
      const moving = Math.abs(tx - x) > .002 || Math.abs(ty - y) > .002
      if (!moving) { x = tx; y = ty }
      layers.forEach((layer, i) => { layer.style.transform = 'translate3d(' + (-x * amounts[i]).toFixed(2) + 'px,' + (-y * amounts[i]).toFixed(2) + 'px,0)' })
      if (moving) frameId = requestAnimationFrame(frame)
      else { frameId = 0; lastFrame = 0 }
    }
    const wake = () => { if (!frameId && !reduced.matches) frameId = requestAnimationFrame(frame) }
    const move = (e: PointerEvent) => {
      if (reduced.matches || !fine.matches || !['mouse', 'pen'].includes(e.pointerType)) return
      tx = 2 * e.clientX / innerWidth - 1
      ty = 2 * e.clientY / innerHeight - 1
      wake()
    }
    const leave = () => { tx = ty = 0; wake() }
    const reset = () => {
      if (frameId) cancelAnimationFrame(frameId)
      frameId = 0
      lastFrame = 0
      x = y = tx = ty = 0
      layers.forEach(layer => { layer.style.transform = 'none' })
    }
    window.addEventListener('pointermove', move, { passive: true })
    document.documentElement.addEventListener('pointerleave', leave)
    reduced.addEventListener('change', reset)
    return () => {
      reset()
      window.removeEventListener('pointermove', move)
      document.documentElement.removeEventListener('pointerleave', leave)
      reduced.removeEventListener('change', reset)
    }
  }, [])

  return (
    <div ref={root} className="supernova-atmosphere" aria-hidden="true">
      <div className="supernova-wallpaper" />
      <svg className="supernova-defs" width="0" height="0" focusable="false">
        <defs ref={controlDefs} />
        <defs>
          <filter ref={filter} id="rt-liquid-header" filterUnits="userSpaceOnUse" primitiveUnits="userSpaceOnUse" colorInterpolationFilters="sRGB">
            <feImage ref={image} preserveAspectRatio="none" result="refraction-map" />
            <feDisplacementMap ref={displacement} in="SourceGraphic" in2="refraction-map" xChannelSelector="R" yChannelSelector="G" />
          </filter>
          <GlassFilter id="rt-glass-near" softness={.4} strength={.54} />
          <GlassFilter id="rt-glass-mid" softness={.7} strength={.44} />
          <filter id="rt-glass-far" x="-60%" y="-60%" width="220%" height="220%">
            <feGaussianBlur in="SourceGraphic" stdDeviation="1.9" /><feComponentTransfer><feFuncA type="linear" slope=".31" /></feComponentTransfer>
          </filter>
          <g id="rt-star"><path d="M0 -25 Q3 -6 22 0 Q3 6 0 25 Q-3 6 -22 0 Q-3 -6 0 -25Z" /></g>
          <g id="rt-orbit"><ellipse rx="23" ry="15" transform="rotate(-28)" /><circle r="8" /><circle cx="20" cy="-13" r="3" /></g>
          <g id="rt-loop"><path d="M-26 8 C-30 -6 -17 -16 -7 -8 S8 17 20 4 S25 -14 12 -17 C2 -19 -1 0 -1 5 S4 18 13 16" /></g>
          <g id="rt-diamond"><path d="M0 -23 L20 0 L0 23 L-20 0Z M0 -13 L11 0 L0 13 L-11 0Z" /></g>
          <g id="rt-crescent"><path d="M14 -24 A26 26 0 1 0 20 20 Q-4 22 -6 0 Q-7 -15 14 -24Z" /></g>
          <g id="rt-heart"><path d="M0 21 C-13 9 -26 -2 -23 -12 C-20 -24 -8 -24 0 -13 C8 -24 20 -24 23 -12 C26 -2 13 9 0 21Z" /></g>
          <g id="rt-spark"><path d="M0 -25V25 M-25 0H25 M-17 -17L17 17 M-17 17L17 -17" /></g>
        </defs>
      </svg>
      <div className="supernova-art">
        {SHAPES.map((layer, i) => (
          <svg key={i} className="supernova-depth" data-depth={i} viewBox="0 0 1000 800" preserveAspectRatio="xMidYMid slice" focusable="false">
            <g className="supernova-doodle">
              {layer.map(([shape, transform], j) => <use key={j} href={'#rt-' + shape} transform={transform} />)}
            </g>
          </svg>
        ))}
      </div>
    </div>
  )
}

import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import type { PromptState } from '../../types'
import PromptSettingsPanel from './PromptSettingsPanel'

const prompts: PromptState = {
  active: 'custom_spanish',
  factory_ids: ['ja_to_en'],
  presets: {
    ja_to_en: {
      name: 'Japanese to English',
      source_language: 'ja',
      target_language: 'English',
      template: 'Translate Japanese subtitles into English.',
    },
    custom_spanish: {
      name: 'Shiro1213312',
      source_language: 'es',
      target_language: 'Russian',
      template: 'Translate Spanish subtitles into Russian.',
    },
  },
}

describe('PromptSettingsPanel', () => {
  it('shows the actual backend error when saving fails', async () => {
    const onSave = vi.fn().mockRejectedValue({
      response: { data: { detail: "No STT model supports 'xx'" } },
    })
    render(
      <PromptSettingsPanel
        prompts={structuredClone(prompts)}
        onChange={vi.fn()}
        onSave={onSave}
        onReset={vi.fn()}
        onDelete={vi.fn()}
        capabilities={null}
        modelPath="gemma.gguf"
      />,
    )

    fireEvent.click(screen.getByRole('button', { name: 'Edit current' }))
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(screen.getByText("No STT model supports 'xx'")).toBeInTheDocument())
  })

  it('uses standalone legacy gender and recognizes a custom Windows model path without capabilities', () => {
    const state = structuredClone(prompts)
    state.presets.custom_spanish.template = 'speaker gender: ignored; style: ignored.\n gender: female.\n STYLE: polite. Extra'
    Object.assign(state.presets.custom_spanish, { plamo_style: null, plamo_gender: false })
    render(<PromptSettingsPanel prompts={state} onChange={vi.fn()} onSave={vi.fn()} onReset={vi.fn()} onDelete={vi.fn()}
      capabilities={null} modelPath={'C:\\custom\\translate-plamo-3-sub-0.8b-Q4_K_M.gguf'} />)
    expect(screen.getByRole('button', { name: 'Speaker gender: Female' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Style: polite' })).toBeDisabled()
  })
})

import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import SelectField from './SelectField'
import { LANGUAGE_OPTIONS } from './languages'

describe('SelectField', () => {
  it('filters searchable options in the same field and commits selection', () => {
    const onChange = vi.fn()
    render(
      <SelectField
        label="Translation preset"
        value="en_to_ru"
        searchable
        options={[
          { value: 'en_to_ru', label: 'English to Russian' },
          { value: 'ja_to_ru', label: 'Japanese to Russian' },
        ]}
        onChange={onChange}
      />,
    )

    fireEvent.click(screen.getByRole('button', { name: /Translation preset: English to Russian/i }))
    const search = screen.getByRole('textbox', { name: 'Translation preset search' })
    fireEvent.change(search, { target: { value: 'japan' } })

    expect(screen.queryByRole('option', { name: 'English to Russian' })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('option', { name: 'Japanese to Russian' }))
    expect(onChange).toHaveBeenCalledWith('ja_to_ru')
  })

  it('does not open or change a disabled field', () => {
    const onChange = vi.fn()
    render(
      <SelectField
        label="ASR model"
        value="auto"
        disabled
        options={[{ value: 'auto', label: 'Auto English' }]}
        onChange={onChange}
      />,
    )

    fireEvent.click(screen.getByRole('button', { name: 'ASR model: Auto English' }))
    expect(screen.queryByRole('listbox')).not.toBeInTheDocument()
    expect(onChange).not.toHaveBeenCalled()
  })

  it.each([
    'Cantonese', 'Wu', 'Wuu', 'Min', 'Min Nan', 'Southern Min', 'Hokkien',
    'Hakka', 'Gan', 'Xiang', 'Jin', 'yue', 'nan', 'hak', 'hsn', 'cjy', 'wuu',
  ])(
    'finds the existing Chinese option when searching for %s',
    query => {
      render(
        <SelectField
          label="Source language"
          value="en"
          options={LANGUAGE_OPTIONS}
          searchable
          onChange={vi.fn()}
        />,
      )

      fireEvent.click(screen.getByRole('button', { name: 'Source language: English (en)' }))
      fireEvent.change(screen.getByRole('textbox', { name: 'Source language search' }), {
        target: { value: query },
      })

      expect(screen.getByRole('option', { name: 'Chinese (zh)' })).toBeInTheDocument()
      expect(LANGUAGE_OPTIONS.filter(option => option.value === 'zh')).toHaveLength(1)
      for (const code of ['nan', 'hak', 'hsn', 'cjy', 'wuu']) {
        expect(LANGUAGE_OPTIONS.some(option => option.value === code)).toBe(false)
      }
    },
  )
})

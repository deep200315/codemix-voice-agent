import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';

import { SearchInput } from './SearchInput';

describe('SearchInput', () => {
  it('reports typing, clears on Escape and with the clear button', async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    render(<SearchInput value="late" onChange={onChange} aria-label="Search" />);

    const box = screen.getByRole('searchbox', { name: 'Search' });
    await user.type(box, 'r');
    expect(onChange).toHaveBeenLastCalledWith('later');

    await user.click(screen.getByRole('button', { name: 'Clear search' }));
    expect(onChange).toHaveBeenLastCalledWith('');
    expect(box).toHaveFocus();

    onChange.mockClear();
    box.focus();
    await user.keyboard('{Escape}');
    expect(onChange).toHaveBeenCalledWith('');
  });

  it('focuses from the shortcut key unless another field has focus', async () => {
    const user = userEvent.setup();
    render(
      <>
        <SearchInput value="" onChange={() => {}} aria-label="Search" shortcutKey="/" />
        <input aria-label="Other" />
      </>,
    );

    const box = screen.getByRole('searchbox', { name: 'Search' });
    expect(screen.getByText('/')).toBeInTheDocument();
    await user.keyboard('/');
    expect(box).toHaveFocus();

    const other = screen.getByRole('textbox', { name: 'Other' });
    await user.click(other);
    await user.keyboard('/');
    expect(other).toHaveFocus();
    expect(other).toHaveValue('/');
  });
});

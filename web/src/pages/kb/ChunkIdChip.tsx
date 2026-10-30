import { Check } from 'lucide-react';
import { useEffect, useState } from 'react';

import { Chip } from '@/components/Chip/Chip';
import { useToast } from '@/components/Toast/useToast';

const COPIED_MS = 1500;

/** Writes `text` to the clipboard; falls back to a hidden textarea for insecure contexts. */
async function copyText(text: string): Promise<boolean> {
  try {
    if (typeof navigator !== 'undefined' && navigator.clipboard) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // permission denied or no secure context: try the legacy path
  }
  try {
    const area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand('copy');
    area.remove();
    return ok;
  } catch {
    return false;
  }
}

export interface ChunkIdChipProps {
  /** `<doc>#<n>`, the id the agent cites. */
  id: string;
}

/** The chunk id as a mono chip; click copies it (to paste into a config, a test or a search). */
export function ChunkIdChip({ id }: ChunkIdChipProps) {
  const { error } = useToast();
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!copied) return;
    const timer = setTimeout(() => setCopied(false), COPIED_MS);
    return () => clearTimeout(timer);
  }, [copied]);

  const copy = async () => {
    if (await copyText(id)) setCopied(true);
    else error('Could not copy the chunk id', id);
  };

  return (
    <Chip
      mono
      size="sm"
      tone={copied ? 'ok' : 'neutral'}
      icon={copied ? <Check /> : undefined}
      onClick={() => void copy()}
      aria-label={copied ? `Copied ${id}` : `Copy chunk id ${id}`}
      title="Copy chunk id"
    >
      {id}
    </Chip>
  );
}

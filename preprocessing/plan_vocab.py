"""Freeze the complete observed source-header union before full processing."""
import argparse
import hashlib
import json
from pathlib import Path
from core import extend_vocabulary, write_json_atomic
from downstream import BCIC_CHANNELS, OPENBMI_CHANNELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    root = parser.parse_args().root
    observed = json.loads((root / 'inventory' / 'observed_channel_union.json').read_text())
    required = observed + BCIC_CHANNELS + OPENBMI_CHANNELS
    path = root / 'channel_vocab_plan.json'
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        existing = json.loads((root / 'channel_vocab.json').read_text(encoding='utf-8'))
        digest = hashlib.sha256((root / 'channel_vocab.json').read_bytes()).hexdigest()
        if digest != previous['sha256'] or not set(required).issubset(existing):
            raise ValueError('Frozen channel vocabulary differs from the current source headers')
        print('Channel vocabulary already complete; kept %d electrode IDs' % len(existing), flush=True)
        return
    extend_vocabulary(root / 'channel_vocab.json', required)
    vocabulary = json.loads((root / 'channel_vocab.json').read_text(encoding='utf-8'))
    write_json_atomic(path, {'channel_count': len(vocabulary),
                            'sha256': hashlib.sha256((root / 'channel_vocab.json').read_bytes()).hexdigest()})
    print('Channel vocabulary complete: %d electrode IDs' % len(vocabulary), flush=True)


if __name__ == '__main__':
    main()

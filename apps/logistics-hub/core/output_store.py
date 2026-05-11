from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

ROOT = Path('/root/autodl-tmp/Agent')
OUTPUT_DIR = ROOT / 'outputs_api'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_report(report_payload: Dict[str, Any], hub_name: str, year: int) -> Dict[str, str]:
    safe_name = hub_name.replace('/', '_').replace(' ', '_')
    md_path = OUTPUT_DIR / f'{year}_{safe_name}_report.md'
    json_path = OUTPUT_DIR / f'{year}_{safe_name}_report.json'

    md_path.write_text(report_payload['markdown'], encoding='utf-8')
    json_path.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2), encoding='utf-8')

    return {
        'markdown_path': str(md_path),
        'json_path': str(json_path),
    }

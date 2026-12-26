"""The browser models must match scikit-learn."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "web")]
import build  # noqa: E402
from train_voice import load_data, make_model  # noqa: E402
from utils import eye_ranges, load  # noqa: E402
from voice import FEATURES  # noqa: E402

NODE = """
const fs=require('fs'),d=process.argv[1],S=require(d+'/model.js'),b=fs.readFileSync(d+'/eye.bin');
const m=S.create(JSON.parse(fs.readFileSync(d+'/model.json')),b.buffer.slice(b.byteOffset,b.byteOffset+b.length));
const q=JSON.parse(fs.readFileSync(0));console.log(JSON.stringify({eye:q.eye.map(m.eye),voice:q.voice.map(m.voice)}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is needed")
def test_browser_matches_python():
    build.main()
    rng = np.random.default_rng(1)
    r = eye_ranges()
    eye = np.array([m for _, m, _ in r]) + rng.normal(size=(500, 6)) * 1.5 * np.array([s for _, _, s in r])
    df, y, people = load_data()
    out = subprocess.run(["node", "-e", NODE, str(ROOT / "dist-web")], capture_output=True, check=True,
                         input=json.dumps({"eye": eye.tolist(), "voice": df[FEATURES].values.tolist()}).encode())
    js = json.loads(out.stdout)
    want = load("eye_clf_70_30").predict_proba(load("eye_scaler_70_30").transform(eye))[:, 1]
    np.testing.assert_allclose(js["eye"], want, atol=1e-6)

    held_out = people[build.sample_people(y, people)]
    train = ~np.isin(people, held_out)
    assert len(set(held_out)) == 6 and len(set(people[train])) == 26
    np.testing.assert_allclose(js["voice"], make_model().fit(df.loc[train, FEATURES], y[train]).predict_proba(df[FEATURES])[:, 1], atol=1e-6)

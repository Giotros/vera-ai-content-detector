# Examples

A few ways I actually use VERA, and how I read what it says.

## Check one image in the browser, no install

Open `VERA.html` and drop the file on the page. This is the quickest route
when someone sends me a picture and I just want a first read.

## Check a video with the local web UI

```bash
pip install -r requirements.txt
python3 app.py
```

Open <http://localhost:5000> and drop the video in. VERA samples up to
8 frames, scores each one, and averages them. A single odd frame will not
decide the verdict on its own, which is what I want.

## Reading a verdict

- *Likely Authentic* or *Likely AI-Generated* with a strong metadata signal
  is the case I trust most. Camera data and GPS, or a known generator
  signature in the file, are hard to argue with.
- *Uncertain* usually means the file has been through a social platform or
  a screenshot. The signals VERA relies on are mostly gone, so the honest
  answer is that the file no longer carries enough evidence.
- When the checks disagree, I look at which ones pulled the score. The
  per-check breakdown is the point of the tool. A single percentage with
  no reasoning would not help me decide anything.

## Summarise a score in your own script

`tools/score_summary.py` is a small standalone helper that turns a numeric
score and a dict of per-check scores into plain text, using the same
thresholds as the detector:

```python
from tools.score_summary import format_summary

print(format_summary(0.82, {"metadata": 0.95, "noise": 0.60, "ela": 0.45}))
```

It has no dependencies and does not touch the detector itself.

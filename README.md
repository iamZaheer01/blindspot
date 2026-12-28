<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="images/banner-still.webp">
  <img src="images/banner.webp" width="100%" alt="Blindspot. The AI says all clear. What could it have missed? Two drawn brain scans side by side with the same amount of blood growing in each. Deep in the brain, a simple stand-in AI notices it at 0.2 ml. Along the skull, it notices nothing until 5.5 ml.">
</picture>

<p align="center">
  <a href="https://github.com/iamZaheer01/blindspot/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/iamZaheer01/blindspot/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11 or newer" src="https://img.shields.io/badge/python-3.11+-1f78b8">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-1f78b8"></a>
</p>

<p align="center">
  <a href="#what-i-found">What I found</a> &nbsp;&nbsp; <a href="#how-it-works">How it works</a> &nbsp;&nbsp; <a href="#does-it-predict-what-the-ai-really-misses">The real test</a> &nbsp;&nbsp; <a href="#run-it">Run it</a> &nbsp;&nbsp; <a href="#what-this-cant-tell-you">Limits</a>
</p>

**I built a tool to find a medical AI's blind spots, then checked it against 155 real brain bleeds.**

Hospitals use AI to spot bleeding on head CT. When it finds something, it says so. When it doesn't, it says nothing
about how hard a bleed would have been to see. Blindspot fills in that silence: it plants made-up bleeds of known sizes
into the patient's own scan, one at a time, and watches when the AI starts to notice.

> [!NOTE]
> **Early research, not a medical device.** Tested with one published AI on 211 real scans.

## What I found

| Question | Answer |
|---|---|
| Where does the AI miss *planted* bleeds? | **Thin layers against the skull.** 91 of 257 needed more than 5 ml or were never caught. Balls in the brain: 469 of 479 caught by 1.3 ml. |
| Do the size limits hold? | **Yes, for planted bleeds.** New shapes at the limit were caught 128 times out of 132 (target 90%). |
| Are planted bleeds like real ones? | **In the brain, roughly.** Real ones had to be about 1.4 times as big. Near the skull, too few cases to say. |
| Does the AI miss *real* bleeds in the same place? | **No sign of it.** It missed 3 of 36 against the skull and 10 of 90 inside the brain. **My prediction failed.** |
| So which real bleeds does it miss? | **Mostly the ones doctors disagree on.** 4 of 122 missed when all three saw a bleed, 13 of 33 when only two did. I noticed this afterwards, so it needs checking on other scans. |

## How it works

![A drawn brain with planted bleeds of 1, 5 and 20 ml, as a ball in the brain and as a thin layer along the skull](images/planted.png)

1. **Take a scan the AI called clear.** If the AI flagged it, Blindspot refuses to give a limit.
2. **Plant a bleed** at a random spot: a lumpy ball inside the brain, or a thin layer if the spot is by the skull.
   Volume is exact, blood never enters bone, and the scan's own noise is kept.
3. **Grow or shrink it** until the AI only just reacts. That is the size this spot needed.
4. **Repeat at 46 spots per region:** skull base, top, edge and deep.
5. **Report a limit** that covers at least 90% of planted bleeds, with 95% confidence, by counting alone.
   When too many of the largest bleeds are missed, it says no size is safe instead of making up a number.

## Results with a real AI on real scans

The AI is the [ResNet-50 + LSTM of Nguyen et al.](https://arxiv.org/abs/2005.10992), trained on the 25,000 scans of the
RSNA 2019 challenge. The scans are four from [CQ500](https://doi.org/10.1016/S0140-6736(18)31645-3) that three
radiologists read as free of bleeding. The AI agreed, scoring them 1% to 10%, and gave 98% to a fifth scan with a bleed.
I counted a planted bleed as caught when the score passed 50%.

![Size needed before the AI noticed, for each planted bleed in four patients](images/real-ai.png)

**Its blind spot, for planted bleeds, is thin blood against the skull.** Of 479 balls planted in the brain, 469 were
caught by 1.3 ml. Of 257 thin layers, 91 needed more than 5 ml or were never caught, 18 of them not even at 30 ml.

| Region | Patient A | Patient B | Patient C | Patient D |
|---|---|---|---|---|
| Deep | 2.5 ml | 1.2 ml | 0.2 ml | 0.4 ml |
| Skull base | none safe | 17.6 ml | 6 ml | none safe |
| Top | 30 ml | none safe | 6 ml | 12.3 ml |
| Edge | none safe | 14.7 ml | none safe | 14.7 ml |

"None safe" means too many bleeds were missed even at 30 ml to promise anything.

- **It reacts to blood, not to the editing.** The same 736 shapes filled with ordinary brain set off no alarms.
- **The limits held overall.** New kinds of bleed at the limit size were caught 128 times out of 132 (target 90%). The
  weakest group was 9 of 12, deep in patient D, where the limit was only 0.4 ml.
- **Patients differed.** Guessing what would be missed from a patient's own scan beat guessing from the other three
  (Brier error 0.075 against 0.089; none of 300 random shuffles of the patients did as well). The gain came from
  patients A and C; for B and D it made no difference. C also has thinner slices (3 mm, the others 5 mm), which may
  explain its part. Four patients can't show how common this is.

## Are planted bleeds a fair stand-in for real ones?

Two radiologists [outlined the bleeds](https://doi.org/10.3389/fnimg.2023.1157565) in 51 CQ500 scans. For each, I erased
the bleed, checked that the AI now said "clear", then grew the real bleed back from its thickest point, using its own
pixels, until the AI noticed. Then I did the same with three planted bleeds at that spot. 29 scans could be used. In 21
the AI still saw something after erasing (blood nobody had outlined, in the two I looked at closely), and one outline
did not contain fresh blood.

![Size needed for real and planted bleeds at the same spot](images/real-bleeds.png)

- **Balls: close, but planted ones are a little easy.** Over 20 patients, a real bleed had to be 1.4 times as big as a
  planted one (95% range 1.0 to 2.5). Both were tiny, about 0.1 ml, which is the smallest size tried, so the true gap
  may be larger.
- **The deep limit fell slightly short.** The four clear patients together give 0.6 ml. 17 of 20 real bleeds were noticed
  by that size: 85%, against a target of 90%. With 20 cases that could be chance.
- **Near the skull: no answer yet.** Only 9 cases, and real and planted sizes did not agree. Several were round bleeds
  that happened to touch the skull, so the blind spot for thin layers is **not confirmed on real bleeds**.
- **These were easy cases.** The AI caught all 50 real bleeds at full size, so I went looking for
  harder ones, below.

An earlier run was thrown away: outlines on tilted scans were misplaced and erasing left faint rings. I fixed both by
looking at the pictures and reran every scan.

## Does it predict what the AI really misses?

**Not from the kind of bleed.** I ran the AI on the other 155 CQ500 scans where at least two of three radiologists saw a
bleed. It missed 17 (11%). If thin blood against the skull were the real blind spot, those bleeds should be missed more
often. I fixed that test before running the AI:

| Bleed | Missed |
|---|---|
| Against the skull (subdural or epidural) | 3 of 36 (8%) |
| Inside the brain | 10 of 90 (11%) |

There is no sign of it (one-sided p = 0.78). All three skull misses had at least one doctor calling the blood old. Old
blood is darker, and Blindspot plants only fresh blood.

![The AI's score on every new bleed scan, by kind of bleed and by how many doctors saw it](images/missed-bleeds.png)

**What did line up with the misses was doubt among the doctors.** When all three saw a bleed the AI missed 4 of 122.
When only two did, it missed 13 of 33. I noticed this afterwards, so it needs checking on other scans.

- **This doesn't show the limits are wrong.** They are about size, and CQ500 says what kind of bleed there is but not how
  big. Skull bleeds that reach a hospital may simply be large enough to see. Outlining the 17 misses would settle it.
- **One I could measure fits.** In one miss all three doctors agreed on, the only bright spot I found was about 4 mm
  wide and 0.06 ml, below the smallest size Blindspot tries. In several others I could not find the bleed, but I am not a
  radiologist.
- **Three scans were swapped after the first scoring.** Two had been read from a version with contrast dye and one from a
  chest scan in the same zip. The answer was the same before and after.
- **This says nothing about false alarms**, as only scans with bleeds were run.

## Before the real scans

The first test used 24 computer-made heads and a simple stand-in AI. The limits held there too: 2,758 of 2,840 new bleeds
at the limit size were caught. Those heads could not show that a patient's own scan predicts better than an average of
other patients. [Full results](docs/made-up-heads.md).

## Run it

You need Python 3.11 or newer. This part uses made-up heads, so no patient data is needed:

```
git clone https://github.com/iamZaheer01/blindspot
cd blindspot
pip install -e ".[dev,dicom]"
python studies/experiment.py   # about 8 minutes on 8 cores
python studies/figures.py
```

To test your own AI, write one function: given a `Scan`, return a function from HU values to a score.

```python
from blindspot import Scan, find_brain, scan_limits

scan = Scan(hu, spacing, find_brain(hu, spacing))  # (slice, row, column), slice 0 at the skull base
for limit in scan_limits(scan, my_detector, threshold).values():
    print(limit)
```

<details>
<summary>Repeating the real-scan tests</summary>

Run `pip install -e ".[dev,dicom,ai]"`. You also need scans from CQ500, and the AI's weights from its authors' Kaggle
page. The weights have no stated licence, so they are not included here, and neither are any scans.

| Script | What it does |
|---|---|
| `studies/convert_weights.py` | Opens the weights file safely |
| `studies/real_ai.py` | Limits for clear scans, about 25 minutes a scan on a laptop |
| `studies/real_bleeds.py` | Real against planted bleeds, using the Seg-CQ500 outlines |
| `studies/fetch_plain.py` | Downloads only the version needed from each CQ500 zip |
| `studies/missed_bleeds.py` | Runs the AI on scans with real bleeds |
| `studies/missed_bleeds_summary.py` | Scores the misses by rules written beforehand |

</details>

## What this can't tell you

- **The promise is about planted bleeds.** Real ones in the brain look slightly harder to see, so the limits are a
  little too hopeful there. For thin layers it isn't known, and the AI's real misses did not cluster there.
- **It may not need to be per patient.** Four real scans hint that it does. If slice thickness explains the
  differences, one map per AI and scanner setting would do the job.
- **The 50% alarm is my choice.** The authors give no setting for whole scans, and another would move every limit.
- **The regions are plain geometry**, not anatomy.
- **Each region's 95% confidence stands alone.** It does not cover all four at once.
- **The search assumes a bigger bleed is no harder to spot** than a smaller one in the same place.
- **The made-up heads were tuned** so the stand-in detector behaved sensibly before the experiment was run.

## Related work

Planted lesions have been used to [train a bleed detector](https://doi.org/10.1016/j.compmedimag.2021.101929) and to
[test AI on PET scans](https://doi.org/10.1002/mp.17694). I found nobody reporting a limit for each patient's own
brain scan, but my search was not exhaustive.

## Data and credits

- **CQ500:** Chilamkurthy et al., *The Lancet* 2018, [doi 10.1016/S0140-6736(18)31645-3](https://doi.org/10.1016/S0140-6736(18)31645-3),
  CC BY-NC-SA 4.0.
- **Seg-CQ500 outlines:** Spahr et al., *Frontiers in Neuroimaging* 2023,
  [doi 10.3389/fnimg.2023.1157565](https://doi.org/10.3389/fnimg.2023.1157565), CC BY 4.0.
- **The AI tested:** Nguyen et al., MIDL 2020, [arXiv 2005.10992](https://arxiv.org/abs/2005.10992).

Every head pictured here is drawn or computer-made. No patient's scan is in this repository.

Built by Mohammad Zaheer Shaik. Code under the [MIT licence](LICENSE).

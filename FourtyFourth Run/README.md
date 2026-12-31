# Test 44 · Numerical stability of prediction-norm fitting
We compared QR and Gram whitening across 60 conditioning-and-cutoff settings.
QR had seven rank or accuracy issues, while Gram whitening had six.
Overly strict cutoffs sometimes retained numerical remnants of an exact zero singular value.
These failures motivated recovery using the fixture’s independently known rank.

# Run 46 · Independent rank-recovery validation
We compared QR/SVD and SVD/eigen implementations across 60 configurations.
Both deficient and full-rank supports recovered their reference predictions.
All 120 fits passed, with maximum prediction error approximately 2.49×10⁻⁹.
The fixture ranks were supplied independently, and condition numbers reached 10⁸.

"""Phase 4: modulation classification.

labels   - modulation classes (what the classifier outputs) and signal families
           (hypotheses about the device/protocol, kept separate)
spec     - dataset conventions: what one example is, the SNR definition, splits
synth    - synthetic example generators (one per class) + receiver impairments
dataset  - building, storing and loading datasets (synthetic now; real and public later)
"""

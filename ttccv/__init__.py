"""TT-CCV: Temporal Transformer framework with probabilistic Chain-of-Custody Verification.

Reference implementation of the framework described in

    N. Nigam, R. Beg, G. Patidar, A. Sahu, C. Devkar, M. S. Khan, P. Saurabh, A. Kumar,
    "Temporal Transformer Framework for Forensic Malware Analysis with Probabilistic
    Chain-of-Custody Verification".

Modules (Section 3 of the paper):
    TELE   - Temporal Evidence Lineage Encoder            (ttccv.model.tele,   Eqs. 1-4)
    ACAT   - Admissibility-Constrained Attention Transformer (ttccv.model.acat, Eqs. 5-7)
    CFC-GN - Causal Forensic Consistency Graph Network    (ttccv.model.cfcgn,  Eqs. 8-9)
    PCCV   - Probabilistic Chain-of-Custody Verifier      (ttccv.model.pccv,   Eqs. 10-11)
    LDF-AL - Legal-Aware Decision Fusion and Audit Layer  (ttccv.model.ldfal,  Eqs. 12-13; ttccv.audit)
"""

__version__ = "1.0.0"

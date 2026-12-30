# Constant lists and linear exceptional sets beyond the Johnson bound for Reed-Solomon codes

Qian Peng and Peiwei Wu  
December 30, 2026  
Correspondence to Qian Peng at [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au).

[Read the paper](main.pdf) · [Typesetting source](main.tex) · [Finite certificates](verify.py) · [Zenodo Concept DOI](https://doi.org/10.5281/zenodo.25788344)

This patch revision (`v1.0.2`, preserving the original release date December 30, 2026) preserves every theorem, constant, and finite certificate in `verify.py` (SHA-256 `3eaa45f4d82210228e05a6f424d77e4b418a1c5f2b145d3b05755260516e5409`) while embedding the complete 120-row certificate table `TABLE` directly into the PDF (Section B.7.2), linking the archived script, strengthening transitions and exposition across Sections 1–8 and Parts B–E, and expanding comparisons with WHIR, DKT, ListFold, Yuan–Zhu, and Gao et al.

For each fixed rate cap $0<\rho<1$, the paper proves a constant scalar list bound and an $O_\rho(rN)$ count of exceptional seeds at some agreement $\rho<\alpha_\rho<\sqrt\rho$. The domain may be any $N$ distinct points of a finite field with characteristic $p>N$. The polynomial curve has degree at most $r$ in one seed. Each close message has its own test on its entire set of agreement positions. The fitting polynomials can depend on that message. The general constants are existential.

## Reading guide

| Question | Location | Scope |
|---|---|---|
| Why does a constant list survive below the Johnson agreement? | Sections 2–8 | The quotient interpolation, the quartic and the moving-point argument |
| What happens at rate one quarter? | Sections 9–11 | Agreement 0.49999995 for arbitrary words. Six messages at 0.49 for the specified pencil example |
| How large are the constants? | B.1 and B.7–B.8 | Eight rows for $N\ge65536$. Field comparisons assume a uniform seed and address only the exceptional-set probability. The fifth-power result requires a formal graph cover |
| What happens near capacity? | C.1–C.9 | Polynomial upper bounds for $p>k-1$ and an exponential derivative requirement for the stated local rank comparison |
| How fast must the global exponent grow? | D.1 | Fixed-index subgroups and dimension $k$. The extra hit covers both rate roundings. The curve uses an extension alphabet |
| What bound applies at agreement 0.49 without a pencil? | E.1–E.5 | For $2\le k\le N/4$ and $N\ge65536$, the coefficient of $rN^2$ is 82722 under $p>N$ and 8135 under $p\ge4.90N$ |

## Reproduction

Use Python 3.10 or later with assertions enabled. The single process uses only the standard library, with no input files, network calls or random external state.

~~~sh
OMP_NUM_THREADS=1 python3 -I -B verify.py
~~~

The program exits with status zero after printing “All finite checks passed.” The array TABLE contains the 120 interval certificates in B.7. The program checks the endpoints, the shifted height costs and field inequalities with exact arithmetic. It obtains the three ranks in C.9 by integral elimination and verifies rational bounds on the logarithms in the product comparison. The last group replays the quadratic estimates and the two finite subgroup examples. The option --details prints additional field comparisons.

The moving-point checks use coefficient polynomials over a prime field with a symbolic center. The program also checks contact at both endpoints of the strict interval, the need for degree below the characteristic in Taylor reconstruction, and all nonempty down-sets of the four-coordinate binary box with four choices of mask orders in three characteristics. The quartic and large-degree controls use deterministic examples. The proof of the general moving-point lemma, the limiting argument, the intersection estimates and the uniform results over fields of varying size are mathematical arguments in the paper. The examples provide consistency checks.

The bibliography is included in the source. To build a separate PDF without modifying the distributed files, run the following commands from this directory with Tectonic available.

~~~sh
mkdir -p build
tectonic --outdir build main.tex
~~~

The manifest covers the other seven files. Check the distributed copies before rebuilding.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
~~~

The manuscript and documentation use CC BY 4.0. The verification program and its embedded certificates use the MIT license. See [LICENSE](LICENSE).

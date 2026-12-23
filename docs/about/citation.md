---
description: How to cite RSATB (arXiv:2612.18676), its license, and who develops it.
---

<p class="rs-kicker">About</p>

# Citing RSATB

<div class="rs-lead" markdown>
If you use RSATB, please cite the paper that introduces it:
[Electronic observables at scale from learned non-orthogonal Hamiltonians](https://arxiv.org/abs/2612.18676),
arXiv:2612.18676 (2026).
</div>

```bibtex
@misc{zhouyin2026rsatb,
  title         = {Electronic observables at scale from learned non-orthogonal Hamiltonians},
  author        = {Zhouyin, Zhanghao and Rossignol, Louis and Gu, Qiangqiang and Guo, Hong},
  year          = {2026},
  eprint        = {2612.18676},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mtrl-sci},
  url           = {https://arxiv.org/abs/2612.18676}
}
```

RSATB's sparse matrices are handled by [VBCSR](https://github.com/DeepElectron/vbcsr). To cite that library, use [arXiv:2609.04397](https://arxiv.org/abs/2609.04397):

```bibtex
@misc{zhouyin2026vbcsr,
  title         = {Accelerating Atom Simulations with Variable-Block Sparse Matrix Library},
  author        = {Zhouyin, Zhanghao and Guo, Hong},
  year          = {2026},
  eprint        = {2609.04397},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mtrl-sci},
  url           = {https://arxiv.org/abs/2609.04397}
}
```

To cite a specific version of RSATB as well:

```bibtex
@software{rsatb,
  author  = {Zhouyin, Zhanghao},
  title   = {{RSATB}: Random State Ab-initio Tight-Binding},
  version = {0.1.0},
  url     = {https://github.com/DeepElectron/rsatb},
  license = {Apache-2.0}
}
```

When reporting results, record the RSATB version and archive the run's
`summary.json`, which records the resolved input.

## Author

RSATB is developed by [Zhanghao Zhouyin](https://floatingcatty.github.io/),
Department of Physics, McGill University ·
[ORCID](https://orcid.org/0000-0002-0954-1650) ·
[Google Scholar](https://scholar.google.com/citations?user=vSMmfvUAAAAJ).

## License

RSATB is available under the
[Apache License 2.0](https://github.com/DeepElectron/rsatb/blob/main/LICENSE).

!!! note "Research software"
    RSATB is under active development. For production science, record the
    version and input, check stochastic convergence with `nsamples`, and check
    the spectral or time resolution of every reported observable.

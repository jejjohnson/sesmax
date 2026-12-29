# Terms

The term algebra a model's right-hand side is built from. A tendency is a sum of terms, each tagged explicit or implicit; `partition` splits a term tree into the two sums and `build_diffrax_terms` turns them into the diffrax terms an explicit or IMEX solver takes. The algebra lives in [systemax](https://github.com/jejjohnson/systemax) (`systemax.core`), which holds what a model of any system needs, and `sesmax_core.terms` re-exports it unchanged: either import gives the same objects.

::: sesmax_core.terms

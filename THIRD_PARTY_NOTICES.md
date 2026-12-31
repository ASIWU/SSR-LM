# Third-party notices

## llama2.c

`ssr_lm/encoder.py` contains code adapted from
[model.py in Andrej Karpathy's llama2.c](https://github.com/karpathy/llama2.c/blob/master/model.py).
The upstream project is distributed under the
[MIT License](https://github.com/karpathy/llama2.c/blob/master/LICENSE), with the
following original copyright notice:

```text
Copyright (c) 2023 Andrej
```

This notice and the full MIT license terms are retained in the root
[LICENSE](LICENSE) file. SSR-LM contributions are also covered by that MIT license
and have their own copyright notice there.

SSR-LM adapts the encoder for bidirectional attention, explicit padding-mask
handling, and checkpoint-compatible RNA embedding inference.

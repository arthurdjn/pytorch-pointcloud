---
name: deprecation
description: Rename, move, remove or change something public in torch_pointcloud without breaking the code of users. Covers the shim, its warning and its test, and the later removal.
---

# I change something public

The former spelling keeps working and warns. It is deleted in a later release.

## When

The change renames, moves, removes or alters something users can reach: a name they import from `torch_pointcloud`
without a leading underscore, an argument or its default, a registered model name, a `state_dict` key.

Break it without a shim only when the shim costs more than the change, and ask the maintainer first.

## Steps

1. Write a shim that gives the former result, in one of the shapes below.
2. Make it warn, with a `FutureWarning` (Python hides a `DeprecationWarning` from the users of a library):

   ```
   `<old>` is deprecated since <release> and will be removed in a future release; use `<new>` instead.
   ```

   `<release>` is the next one: `version` in `pyproject.toml` on `main` is the last one that shipped. Never say in
   which release the shim goes away. The docstring says the same in one line.
3. Use the new spelling everywhere else: `git grep -n '<old>' src examples docs tests`.
4. Test the shim next to the tests of its module: it warns and gives the result of the new spelling, as in
   `test_randlanet_random_max_pool_is_deprecated`.
5. Add one line under `Unreleased` in `CHANGELOG.md`: the old name, the new one, and that the old one still works.

## Shapes

**Moved or renamed function or class.** The former one keeps its signature and calls the new one. `stacklevel=2` makes
the warning point at the caller.

```python
def random_max_pool(
    x: Tensor,
    pos: Tensor,
    batch: Tensor,
    factor: int,
    num_neighbors: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Deprecated alias of `random_pool` with `reduce="max"`."""
    warnings.warn(
        "`random_max_pool` is deprecated since 0.0.19 and will be removed in a future release; use `random_pool` "
        "instead.",
        FutureWarning,
        stacklevel=2,
    )
    return random_pool(x, pos, batch, factor, num_neighbors)
```

**Argument that became required, unused or different.** It stays optional; when it is missing, or has the former type,
the code warns and does what it did before: `dir_offset` in `layers/anchors.py`, `class_groups` in
`losses/centerpoint.py`.

**Renamed `state_dict` key.** A load pre-hook renames the former keys and warns: `_rename_former_out_norm_keys` in
`models/pointnet.py`. This is for the files of users. For registered weights, map the keys in `pretrained_filter_fn`.

**Renamed checkpoint.** One decorator per former name, above `register_model`, and one row
`(<former name>, <name>, None)` in `FORMER_NAMES` of `tests/models/test_registered_models.py`:

```python
@deprecated_model("pointnet.scanobjectnn", deprecated_in="0.0.20")
@register_model("pointnet-base.scanobjectnn", task="classification", ...)
```

## Remove a shim

When the maintainer asks for it, and only after a release has shipped with the warning. `git grep -n FutureWarning src`
and `git grep -n '@deprecated_model' src` list the shims. Delete the shim, its test and its `FORMER_NAMES` row, and add a
line to `CHANGELOG.md`.

## What can go wrong

- The warning points inside the library: it is raised in a helper, so `stacklevel` must be higher.
- `test_registered_former_names_resolve_until_their_removal` fails on `None`: it compares that field with the current
  version. Skip its first assertion for the row.
- The library warns by itself: one of its models, examples or tests still uses the former spelling.

Next: a changed `state_dict` or model is checked with `pretrained-regression`, and the Hub repository of a renamed
checkpoint is moved with `hf-model-cards`.

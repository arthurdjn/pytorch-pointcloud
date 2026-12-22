---
name: deprecation
description: How torch-pointcloud deprecates public API instead of breaking it, and how the warning, docstring and changelog are worded. Use it whenever a change renames, moves, removes or alters the behaviour of something public in `src/torch_pointcloud` (a function, class, method, argument, default value, return value, registered model name or `state_dict` key), and whenever you write, edit or review a `FutureWarning`, a "deprecated" docstring, a compatibility shim or alias, a `@deprecated_model` decorator or a `CHANGELOG.md` line about a deprecation or a removal, even when the user only says "rename this", "move it to layers", "make this argument required" or "drop the old name".
---

# Deprecating public API in torch-pointcloud

Someone upgrading must not meet a bare `AttributeError`, `TypeError`, "not registered" or missing-key error for
code that worked on the previous release. The old spelling keeps working and warns, the new one is documented, and
the old one is deleted later, in a release of its own.

## The policy

1. **Deprecate before breaking.** Anything importable from `torch_pointcloud` without a leading underscore, any
   registered model name and any `state_dict` key of a released model is public. Changing one leaves a shim that
   gives the former result and emits a `FutureWarning`. Never `DeprecationWarning`: Python hides it from the users
   of a library.
2. **Break directly only when a shim costs more than the change**, for instance when the old and new behaviours
   cannot live behind one signature. Tell the user before doing it, and write the changelog line as a breaking
   change.
3. **Name the release that deprecated it, never the release that removes it.** The removal is always "a future
   release", in the warning, the docstring and the changelog alike.
4. **One changelog line and one test per shim.**

## Wording

The warning follows one pattern:

```
`<old>` is deprecated since <release> and will be removed in a future release; use `<new>` instead.
```

- `<release>` is the next release to ship. `version` in `pyproject.toml` is the last released one, so `0.0.19`
  there means the shim says `since 0.0.20`. A worktree can lag behind: read it from
  `git show origin/main:pyproject.toml`.
- Say what to write instead, precisely enough to paste: the new import path, the new argument, the value that
  keeps the former behaviour.
- Docstrings follow the same rule. A shim's docstring is one line (`"""Deprecated alias of
  `torch_pointcloud.ops.serialization.serialize`."""`); a deprecated argument says so in its `Args:` entry
  ("Omitting it is deprecated since 0.0.19 and will be removed in a future release.").
- These never appear: "will be removed in 0.0.21", "an error from 0.0.20", "accepted until 0.0.20", "raises in
  0.0.20", or any other release number attached to the removal.

In `CHANGELOG.md`, one line under `Unreleased` names old and new and states that the old one still works:

```markdown
- Moved `PositionEmbeddingSine` from `models.pointgpt` to `layers`. The former class still works with a
  `FutureWarning` and will be removed in a future release.
```

## The shapes a deprecation takes

Read the example named for the shape at hand and mirror it.

### A moved or renamed function or class

A shim stays at the former location, keeps the former signature and delegates to the new one. Examples: `serialize`
in `models/point_transformer_v3.py`, `random_max_pool` in `models/randlanet.py`, `PositionEmbeddingSine` in
`models/pointgpt.py` (a subclass that maps the former argument order and scale onto the new class).

```python
def serialize(
    pos_grid: Tensor,
    batch: Tensor,
    orders: Sequence[SerializationOrder],
    shuffle: bool = False,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Deprecated alias of `torch_pointcloud.ops.serialization.serialize`."""
    warnings.warn(
        "`torch_pointcloud.models.point_transformer_v3.serialize` is deprecated since 0.0.20 and will be removed in "
        "a future release; use `torch_pointcloud.ops.serialization.serialize` instead.",
        FutureWarning,
        stacklevel=2,
    )
    return serialization.serialize(pos_grid, batch, orders, shuffle)
```

`stacklevel=2` makes the warning point at the caller's line. Use a higher level only when the `warnings.warn` call
sits in a helper below the public function, as in `_registry.py`. The library's own code calls the new spelling, so
no model, example or doc page triggers the warning.

### An argument that became required, was dropped or changed meaning

The former call still runs: the argument stays `Optional` (or keeps accepting the former type), the constructor
warns and substitutes the former behaviour. Examples: `dir_offset` in `layers/anchors.py` (omitting it warns and
uses the former default), `class_groups` in `losses/centerpoint.py` (an `int` is still accepted and converted),
`height_code` and `num_proposals` in `losses/transfusion.py` (a new required choice, and an argument that became
unused).

```python
if dir_offset is None:
    warnings.warn(
        "Omitting `dir_offset` of `AnchorHead` is deprecated since 0.0.19 and will be removed in a future release; "
        "pass the direction offset the weights were trained with (0.78539 was the default).",
        FutureWarning,
        stacklevel=2,
    )
    dir_offset = 0.78539
```

Registered entries and examples pass the argument explicitly, so only a caller relying on the former spelling
sees the warning.

### Renamed `state_dict` keys

A checkpoint saved before the rename still loads. The module registers a load pre-hook that moves the former keys
to their new names and warns when it found any. Example: `_rename_former_out_norm_keys` in `models/pointnet.py`,
registered with `register_load_state_dict_pre_hook` in `PointNetEncoder.__init__`.

```python
warnings.warn(
    f"The `{former}*` keys of `PointNetEncoder` were renamed to `{prefix}out_norm.*` in 0.0.20 and will stop loading "
    "in a future release; save the loaded model's `state_dict` again to update the checkpoint.",
    FutureWarning,
    stacklevel=2,
)
```

This covers checkpoints users saved themselves. Registered weights are a separate matter: convert them or map
the keys in the entry's `pretrained_filter_fn`, and verify a strict load.

### A renamed registered model

`@deprecated_model` from `models/_registry.py`, stacked above `@register_model`, one decorator per former name:

```python
@deprecated_model("pointnet.scanobjectnn", deprecated_in="0.0.20")
@register_model("pointnet-base.scanobjectnn", task="classification", hparams=dict(in_channels=0, num_classes=15))
def pointnet_base(**hparams: Any) -> PointNetClassification:
    return PointNetClassification(**hparams)
```

`create_model` and `model_info` resolve the former name with a `FutureWarning`, and `list_models` hides it. The
warning always reads "the former name will be removed in a future release"; `removed_in` is optional and never
printed. Add the row `(former_name, name, removed_in)` to `FORMER_NAMES` in
`tests/models/test_registered_models.py`; a sweep over the registry fails when a shim has no row. The guard
`test_registered_former_names_resolve_until_their_removal` compares the row's third field to the `pyproject.toml`
version, so a row holding `None` needs that one assertion skipped for it. When weights are published under the
former name, the Hub repository is renamed too: see the `hf-model-cards` skill.

## Tests

One test per shim, next to the tests of the module that holds it. It calls the former spelling inside
`pytest.warns(FutureWarning, match=...)` and compares the result with the new spelling, so the shim is checked
for behaviour and not only for the warning:

```python
def test_randlanet_random_max_pool_is_deprecated(data: Dict[str, Tensor]) -> None:
    torch.manual_seed(0)
    expected = random_pool(data["features"], data["pos"], data["batch"], factor=4, num_neighbors=8)
    torch.manual_seed(0)
    with pytest.warns(FutureWarning, match="random_pool"):
        actual = random_max_pool(data["features"], data["pos"], data["batch"], factor=4, num_neighbors=8)
    for a, e in zip(actual, expected):
        assert torch.equal(a, e)
```

Match on the new name: it is the part of the message a user acts on, and it does not change when the sentence
is reworded.

## Removing a shim

Shims carry no removal date, so nothing expires on its own. A shim is removed when the user asks for it,
normally in the PR that bumps the version, and only once a release has shipped with its warning (its "deprecated
since" release is not later than `version` in `pyproject.toml`). Never remove one as a side effect of other
work. A removal deletes the shim, its test, its `FORMER_NAMES` row if it has one, and adds a changelog line:

```markdown
- Removed `models.randlanet.random_max_pool`, deprecated in 0.0.19; use `random_pool`.
```

`grep -rn "FutureWarning" src/torch_pointcloud` and `grep -rn "deprecated_model(" src/torch_pointcloud` list
every shim with the release that deprecated it.

A `@deprecated_model` that does carry `removed_in` behaves differently: its `FORMER_NAMES` test fails on the
version bump that reaches that release, and the bump PR must delete the decorator and its row before merging.

## Before reporting the change done

- The former spelling runs and gives the former result, under a `FutureWarning` that names the release that
  deprecated it, the replacement, and no removal release.
- Nothing in `src/`, `examples/` or `docs/` still uses the former spelling.
- `CHANGELOG.md` has one line under `Unreleased` naming old and new.
- One test per shim passes, and the suite emits no new `FutureWarning` outside those tests.

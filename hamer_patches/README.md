# hamer patches

Local changes to the `hamer` submodule, kept here because the submodule points at upstream.

Apply after cloning with submodules:

```sh
git -C hamer apply ../hamer_patches/vitpose_model.patch
cp hamer_patches/hamer_udp.py hamer/
```

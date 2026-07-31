# Release process

Releases are built by GitHub Actions from signed-off source in the `master`
branch. A tag must exactly match the version in `pyproject.toml`.

1. Update the version in `pyproject.toml`.
2. Update release-facing documentation when behavior, compatibility, or
   operational requirements changed.
3. Run the checks in the `Development and validation` section of `README.md`.
4. Merge the release change after CI succeeds.
5. Create and push an annotated tag, for example:

   ```bash
   git tag -a v0.3.0 -m "Release v0.3.0"
   git push origin v0.3.0
   ```

The `Release` workflow verifies the tag/version pair, reruns the tests, builds
the wheel and source distribution, validates their metadata, installs the wheel
in an isolated environment, and attaches both artifacts to a generated GitHub
release.

Publishing to PyPI is intentionally not automated until the package name,
maintainer account, and trusted-publishing environment are confirmed. Add PyPI
publishing as a separate protected job rather than storing a long-lived API
token.

The live-backend smoke test is separate because it uses subscription
credentials. Run it manually through the protected `live-smoke` environment
when backend-facing behavior changes.

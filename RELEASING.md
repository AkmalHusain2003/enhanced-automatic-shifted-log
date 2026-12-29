# Releasing EASLT

## PyPI Trusted Publishing

Before creating a version tag, configure a Trusted Publisher on the PyPI project:

- Owner: `AkmalHusain2003`
- Repository: `enhanced-automatic-shifted-log`
- Workflow: `release.yml`
- GitHub environment: `pypi`

Create the GitHub environment named `pypi` under repository Settings → Environments.

## Release procedure

1. Merge the release commit to the default branch.
2. Confirm the CI workflow passes on Python 3.10–3.13.
3. Confirm the package version in `pyproject.toml` and `src/EASLT/__init__.py` is identical.
4. Create and push the matching version tag:

   ```bash
   git tag v1.0.0
   git push origin v1.0.0
   ```

The release workflow validates the tag, runs tests, builds and checks the wheel and source distribution, publishes to PyPI using Trusted Publishing, and creates a GitHub Release with both distributions attached.

## Important

PyPI releases are immutable. If a published release contains a defect, publish a new patch version rather than attempting to replace the existing files.

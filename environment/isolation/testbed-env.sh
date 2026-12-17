# Sourced by BASH_ENV for every non-interactive bash in the P1.7 new-environment
# solve container. Puts the testbed interpreter first on PATH so `python`,
# `pip` and `pytest` resolve to /opt/miniconda3/envs/testbed/bin, matching the
# environment the official evaluation script activates explicitly.
case ":$PATH:" in
  *:/opt/miniconda3/envs/testbed/bin:*) ;;
  *) export PATH="/opt/miniconda3/envs/testbed/bin:$PATH" ;;
esac
export CONDA_PREFIX="/opt/miniconda3/envs/testbed"
export CONDA_DEFAULT_ENV="testbed"

#  Copyright (c) 2022 CogAI Lab.
#  All rights reserved.
#
#  Licensed under the AGPLv3 license. See LICENSE in the project root for license information.

from __future__ import annotations


def resolve_run_setup(config: dict, run_setup_config: dict | str, experiment_type: str):
    if isinstance(run_setup_config, str):
        # FIXME: rename to run_setup
        run_setup_config = config['run_setups'][run_setup_config]

    if experiment_type == 'layered':
        from hima.experiments.temporal_pooling.test_on_obs_layered import RunSetup
        return RunSetup(**run_setup_config)
    else:
        KeyError(f'Experiment type {experiment_type} is not supported')

#  Copyright (c) 2022 CogAI Lab.
#  All rights reserved.
#
#  Licensed under the AGPLv3 license. See LICENSE in the project root for license information.

from hima.common.run_utils import (
    get_run_command_arg_parser, run_experiment
)
from hima.experiments.motivation.test_empowerment import GwEmpowermentTest
from hima.experiments.motivation.test_striatum import GwStriatumTest
from hima.experiments.motivation.test_td_lambda import GwTDLambdaTest


if __name__ == '__main__':
    run_experiment(
        run_command_parser=get_run_command_arg_parser(),
        experiment_runner_registry={
            'motivation.emp': GwEmpowermentTest,
            'motivation.str': GwStriatumTest,
            'motivation.tdlambda': GwTDLambdaTest
        }
    )

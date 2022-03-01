# -----------------------------------------------------------------------------------------------
# © 2022 Autonomous Non-Profit Organization "CogAI Lab" (CogAI Lab);
# CogAI Lab (National Research University). All rights reserved.
# 
# Licensed under the AGPLv3 license. See LICENSE in the project root for license information.
# -----------------------------------------------------------------------------------------------

from htm_rl.agents.agent import Agent
from htm_rl.envs.env import Env, unwrap as env_unwrap
from htm_rl.scenarios.standard.scenario import Scenario
from htm_rl.scenarios.utils import ProgressPoint


class Debugger:
    scenario: Scenario
    env: Env
    progress: ProgressPoint

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.env = env_unwrap(scenario.env)
        self.progress = scenario.progress

    @property
    def agent(self) -> Agent:
        return self.scenario.agent

    @property
    def _default_env_identifier(self):
        config = self.scenario.config
        return f'{config["env_seed"]}'

    @property
    def _default_config_identifier(self) -> str:
        config = self.scenario.config
        return f'{config["agent"]}_{config["env_seed"]}_{config["agent_seed"]}'

    @property
    def _default_progress_identifier(self) -> str:
        if self.progress.is_new_episode:
            return f'{self.progress.episode}'
        return f'{self.progress.episode}_{self.progress.step}'

    @property
    def train_eval_mark(self):
        is_train = self.scenario.mode == 'train'
        train_eval_mark = 'A' if is_train else 'Z'
        return train_eval_mark

    def get_episode_filename(self, pp: ProgressPoint, train_eval_mark: str):
        config_id = self._default_config_identifier
        pp_id = f'{pp.episode}_{train_eval_mark}_{pp.step}'
        return f'end_episode_{config_id}_{pp_id}'

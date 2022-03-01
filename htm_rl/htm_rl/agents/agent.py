# -----------------------------------------------------------------------------------------------
# © 2022 Autonomous Non-Profit Organization "CogAI Lab" (CogAI Lab);
# CogAI Lab (National Research University). All rights reserved.
# 
# Licensed under the AGPLv3 license. See LICENSE in the project root for license information.
# -----------------------------------------------------------------------------------------------

from typing import Any

from htm_rl.common.sdr import SparseSdr


class Agent:

    @property
    def name(self):
        raise NotImplementedError

    def act(self, reward: float, state: SparseSdr, first: bool) -> Any:
        raise NotImplementedError

    def get_info(self) -> dict:
        return dict()


class Wrapper(Agent):
    agent: Agent
    root_agent: Agent

    def __init__(self, agent: Agent):
        self.agent = agent
        self.root_agent = unwrap(agent)

    @property
    def name(self):
        return self.agent.name

    def act(self, reward: float, state: SparseSdr, first: bool) -> Any:
        return self.agent.act(reward, state, first)

    def get_info(self) -> dict:
        return self.agent.get_info()


def unwrap(agent):
    while isinstance(agent, Wrapper):
        agent = agent.agent
    return agent

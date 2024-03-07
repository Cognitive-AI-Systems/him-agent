#  Copyright (c) 2022 CogAI Lab.
#  All rights reserved.
#
#  Licensed under the AGPLv3 license. See LICENSE in the project root for license information.
from __future__ import annotations

from typing import Any, Callable, TYPE_CHECKING

from hima.common.config.base import TConfig
from hima.common.utils import prepend_dict_keys
from hima.experiments.temporal_pooling.graph.global_vars import VARS_TRACKING_ENABLED
from hima.experiments.temporal_pooling.graph.stream import Stream, SdrStream
from hima.experiments.temporal_pooling.stats.metrics import TMetrics

TTrackedStreams = dict[str, Stream]

# TrackerBlock.handle method signature. NB: doesn't return anything
TGeneralHandler = Callable[[Stream, Any, bool], None]

# A signature of each individual tracker's method that handle an event. NB: returns metrics.
TTrackerHandler = Callable[[Any, bool], TMetrics]

if TYPE_CHECKING:
    from hima.experiments.temporal_pooling.graph.model import Model


class TrackerBlock:
    """
    TrackerBlock wraps a single tracker object in a block to be used in a model graph.

    It loosely binds tracked streams with the tracker's handling methods by re-routing
    a stream's "on_change" event to the corresponding handling method. That is, any stream
    knows only about TrackerBlocks, and these blocks know how to re-route events to
    the corresponding trackers' handling methods.

    The block also takes the burden of collecting the emitted metrics and placing them
    to the model's centralized metrics storage.
    """
    model: Model
    name: str
    # stream_name -> tracker.on_xxx
    track: dict[str, list[TTrackerHandler]]
    # each tracker listen special `enabled` stream, which controls trackers' activity
    enabled: Stream
    supported: bool

    # tracker object
    tracker: Any

    def __init__(self, model: Model, name: str, tracker: TConfig, on: dict[str, Stream]):
        self.model = model
        self.name = name
        self.tracker = self.model.config.resolve_object(tracker, on=on, model=self.model)

        # some trackers may find they are not supported for current model (=config)
        self.supported = not hasattr(self.tracker, 'supported') or self.tracker.supported
        if not self.supported:
            return

        self.enabled = model.streams[VARS_TRACKING_ENABLED]

        self.track = {}
        for handler_name, stream in on.items():
            is_already_tracked = stream.name in self.track
            if not is_already_tracked:
                # register general handler
                stream.track(tracker=self.handle)
                self.track[stream.name] = []

            # save particular handler
            handler = self.get_handler(self.tracker, handler_name)
            self.track[stream.name].append(handler)

    def handle(self, stream: Stream | SdrStream, new_value, reset: bool):
        if not self.enabled.get():
            return

        for handler in self.track[stream.name]:
            metrics = handler(new_value, reset)
            metrics = self.personalize_metrics(metrics)
            if metrics:
                self.model.metrics |= metrics

    def personalize_metrics(self, metrics: TMetrics):
        return prepend_dict_keys(metrics, self.name, separator='/')

    @staticmethod
    def get_handler(tracker, handler_name: str) -> TTrackerHandler:
        return getattr(tracker, f'on_{handler_name}')

"""GraphNode: the rclpy node that carries the robot's whole surface.

Wires the publish side (sensors) and the command side (ports) onto one
node and re-publishes current state on a wall timer (observation never
advances the world). The bound engine, config, and sim-owner thread
arrive as constructor parameters; nothing here knows how the world was
built, which engine runs it, or what counts as success.

The on-graph node name stays ``robot_bridge`` (agent-visible surface;
frozen).

Fork addition: under the free-running clock (``clock`` given) the node
also serves the start service (``freerun.START_SERVICE``,
``std_srvs/Trigger``).
"""

from __future__ import annotations

from rclpy.node import Node

from .controllers import CommandPorts
from .sensors import SensorPublishers

REPUBLISH_PERIOD_S = 0.5  # wall-clock re-publish of current state (no step)


class GraphNode(Node):
    def __init__(self, engine, cfg: dict, sim, clock=None):
        super().__init__("robot_bridge")
        self.sensors = SensorPublishers(self, engine, cfg, sim=sim)
        self.ports = CommandPorts(
            self, engine, cfg, on_step=self.sensors.publish, sim=sim, clock=clock
        )
        # Observation never advances the world: republish on a wall timer.
        self.create_timer(REPUBLISH_PERIOD_S, self.sensors.publish)
        if clock is not None:
            from std_srvs.srv import Trigger

            from .freerun import START_SERVICE

            def on_start(_req, resp):
                started = sim.submit(lambda: self.ports.free_start("service"))
                resp.success = True
                resp.message = ("started: the world now runs with the wall clock"
                                if started else "already started")
                return resp

            self.create_service(Trigger, START_SERVICE, on_start)

    def refresh(self) -> None:
        """Re-align the graph to the world after it changed under us:
        re-apply controller tuning (the simulator rebuilds controllers
        when the world is rebuilt) and push current state to the topics.
        Why the world changed is not this side's business."""
        self.ports.apply_tuning()
        self.sensors.publish()

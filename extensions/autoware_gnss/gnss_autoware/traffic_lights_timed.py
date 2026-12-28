"""Controlled CARLA signal phases for matched straight-road experiments."""

__all__ = ['HoldStraightSignalGreenTimed']


class HoldStraightSignalGreenTimed:
    """Keep selected simulator signals green and their conflicting groups red."""

    def __init__(self, opendrive_ids, green_s):
        self.ids = {str(value) for value in opendrive_ids}
        if not self.ids:
            raise ValueError("Select at least one CARLA traffic signal")
        self.green_s = float(green_s)
        if not 0 < self.green_s < float("inf"):
            raise ValueError("Traffic light green duration must be finite and positive")
        self.reset(None)

    def reset(self, context):
        self.phases = None

    def transform(self, value, context):
        import carla

        if self.phases is None:
            world = context.simulator_runtime.native["world"]
            signals = {str(actor.get_opendrive_id()): actor
                       for actor in world.get_actors().filter("traffic.traffic_light*")}
            missing = self.ids - signals.keys()
            if missing:
                raise RuntimeError(f"Missing selected CARLA traffic lights: {sorted(missing)}")
            targets = [signals[key] for key in sorted(self.ids)]
            target_actor_ids = {actor.id for actor in targets}
            red = {}
            for target in targets:
                for group_member in target.get_group_traffic_lights():
                    if group_member.id == target.id:
                        continue
                    if group_member.id in target_actor_ids:
                        raise ValueError("The selected green lights must belong to separate junction groups")
                    red[group_member.id] = group_member
            for target in targets:
                target.set_green_time(self.green_s)
            self.phases = [(actor, carla.TrafficLightState.Red) for actor in red.values()] + [
                (actor, carla.TrafficLightState.Green) for actor in targets]
            context.record_output("straight_signal_phases", {
                "target_green_duration_s": self.green_s,
                "green_opendrive_ids": sorted(self.ids),
                "red_opendrive_ids": sorted(str(actor.get_opendrive_id()) for actor in red.values()),
            })
        for actor, color in self.phases:
            if actor.state != color:
                actor.set_state(color)
        return None

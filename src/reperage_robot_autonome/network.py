import redis

from reperage_robot_autonome.config_manager import RedisConfig


class RedisClient:
    def __init__(self, config: RedisConfig) -> None:
        self.config = config
        # protocol=2 : le serveur Redis (version Windows) ne supporte pas HELLO (RESP3)
        self.client = redis.StrictRedis(host=self.config.host, port=self.config.port, db=self.config.db, decode_responses=True, protocol=2)

    def send(self, robot_pos: tuple[float, float, float | None], target_pos: tuple[float, float, float]) -> None:
        """Écrit la position du robot et la cible dans Redis, dans un seul pipeline.

        Si l'orientation du robot est None (pas d'orientation calculable), la clé robot_direction est supprimée.
        """
        with self.client.pipeline() as pipe:
            pipe.set('robot_x', robot_pos[0])
            pipe.set('robot_y', robot_pos[1])
            if robot_pos[2] is None:
                pipe.delete('robot_direction')
            else:
                pipe.set('robot_direction', robot_pos[2])

            pipe.set('target_x', target_pos[0])
            pipe.set('target_y', target_pos[1])
            pipe.set('target_direction', target_pos[2])
            pipe.execute()

    def close(self) -> None:
        self.client.close()

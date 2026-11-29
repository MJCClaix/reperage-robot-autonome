import redis

from reperage_robot_autonome.config_manager import RedisConfig


class RedisClient:
    def __init__(self, config: RedisConfig):
        self.config = config
        self.client = redis.StrictRedis(host=self.config.host, port=self.config.port, db=self.config.db, decode_responses=True)

    def send(self, robot_pos: tuple[int, int, int], target_pos: tuple[int, int, int]):
        self.client.set('robot_x', robot_pos[0])
        self.client.set('robot_y', robot_pos[1])
        self.client.set('robot_direction', robot_pos[2])

        self.client.set('target_x', target_pos[0])
        self.client.set('target_y', target_pos[1])
        self.client.set('target_direction', target_pos[2])

    def close(self):
        self.client.close()

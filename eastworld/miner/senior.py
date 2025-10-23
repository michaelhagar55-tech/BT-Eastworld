import json
import math
import os
import time
import re
import random
import traceback
from datetime import datetime, timezone
from typing import Annotated, TypedDict
import numpy as np
import openai

import bittensor as bt

from eastworld.base.miner import BaseMinerNeuron
from eastworld.miner.slam.isam import ISAM2
from eastworld.protocol import Observation

SENSOR_MAX_RANGE = 50.0
MAX_STEP_DISTANCE = 20.0
MIN_STEP_DISTANCE = 5.0
OBSTACLE_MARGIN = 4.0
ITEMS_COUNT_FOR_DELIVERY = 3
SEARCH_TURN_LIMIT = 20
MAX_NAVIGATE_STEPS_BEFORE_REPLAN = 10

NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100
}


class SeniorAgent(BaseMinerNeuron):
    directions = [
        "east",
        "northeast",
        "north",
        "northwest",
        "west",
        "southwest",
        "south",
        "southeast",
    ]
    
    dynamic_known_objects = ["omar", "quinn", "mira", "kade", "rigel"]
    static_known_objects = ["spaceship", "power generator", "resonant fracture projector", "bunker"]
    random_known_objects = ["gear", "lumen fungus"]

    object_to_item = {
        "power generator": "battery pack",
        "lumen fungus": "lumen fungus",
        "brown fungus": "raspberry",
        "gear": "gear",
        "berries": "mushroom"
    }

    target_list = [
        {"name": "power generator", "location": (-83, 80)},
        # {"name": "power generator", "location": (-417, 660)},
        {"name": "kade", "location": (-134, 521)},
        # {"name": "bunker", "location": (200, 200)},
        {"name": "explore", "location": (-120, 380)},
    ]

    dynamic_object_locations = {
        "omar": (0, 0),
        "quinn": (-55, 70),
        "mira": (-63, -39),
        "kade": (-134, 521),
        # "rigel": (-442, 452),
    }
    
    quest_items = {
        "omar": ["battery pack"],
        "quinn": ["gear", "lumen fungus"],
        "mira": [],
        "kade": ["resonant lattice tile"],
        # "rigel": ["battery pack"]
    }

    direction_to_angle = {
        "north": np.pi / 2,  # 90 degrees - up
        "northeast": np.pi / 4,  # 45 degrees - upper right
        "east": 0,  # 0 degrees - right
        "southeast": -np.pi / 4,  # -45 degrees - lower right
        "south": -np.pi / 2,  # -90 degrees - down
        "southwest": -3 * np.pi / 4,  # -135 degrees - lower left
        "west": np.pi,  # 180 degrees or -180 degrees - left
        "northwest": 3 * np.pi / 4,  # 135 degrees - upper left
    }

    def __init__(self, config=None, slam_data: str = None):
        super(SeniorAgent, self).__init__(config=config)
        self.uid = self.metagraph.hotkeys.index(self.wallet.hotkey.ss58_address)
        self.step = 0
        
        self.slam_data = slam_data if slam_data else "slam_data"
        self.slam = ISAM2(load_data=True, data_dir=self.slam_data)
            
        self.last_action = {}
        self.last_action_success = True
        
        self.agent_mode = "navigate"
        self.target = {}
        self.main_target = {}
        self.target_index = 0
        self.search_turns = 0
        self.talk_history = ""
        self.talk_turn = 0
        self.talk_mode_item: dict[str, int] = {} 

        # Path-following parameters
        self.navigate_path = []
        self.navigate_next_index = 0
        self.navigate_path_target = None
        self.navigate_follow_tolerance = 5.0
        self.navigate_replan_threshold = 30.0
        self.navigate_stuck_counter = 0
        self.max_stuck_before_replan = 3
        self.navigate_last_move = None        
        
        self.maze_run_explore_direction = "north"
        self.maze_run_counter = 0

        self.consecutive_collect_attempts = 0
        
        self.last_mira_report_date: datetime.date | None = None
        self.key_fragment = ""

        self.client = openai.AsyncOpenAI(timeout=10)

        self.agent_items: dict[str, int] = {}
        self.lidar_data = {}
        self.odometry_distance = 0.0
        self.odometry_direction = ""
        self.parsed_objects: list[dict] = []
        
    async def forward(self, synapse: Observation) -> Observation:
        start_time = time.time()
        bt.logging.info(f">> Observation: {synapse.items}, {synapse.sensor}, {synapse.perception}, {synapse.action_log}, {synapse.reward}")
    
        self.step += 1
        
        if self.step == 1:
            action = self.handle_first_step_emergency(synapse)
            synapse.action = [action]
            self.last_action = action
            bt.logging.info(f">> Agent Action: {action}")
            return synapse
        
        try:
            self.preprocess_observation(synapse)
            action = await self.decide_next_action(synapse)
        except Exception as e:
            bt.logging.error(f"Decide next action failed: {e}")
            traceback.print_exc()
            # fallback to random move
            direction, distance = self.random_walk(synapse)
            action = {
                "name": "move_in_direction",
                "arguments": {"direction": direction, "distance": distance},
            }
        
        synapse.action = [action]
        self.last_action = action
        bt.logging.info(f">> Agent Action: {action}")
        
        elapsed_time = time.time() - start_time
        bt.logging.info(f"Forward step {self.step} completed in {elapsed_time:.3f}s")
    
        return synapse

    async def openai_response(self, prompt: str) -> str:
        try:
            response = await self.client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=0.3,
            )
            bt.logging.debug(f"OpenAI response: {response.choices[0].message.content.strip()}")
            return response.choices[0].message.content.strip()
        except Exception as e:
            bt.logging.error(f"OpenAI request failed: {e}")
            return "Error: failed to get response from OpenAI."
        
    def handle_first_step_emergency(self, synapse: Observation) -> dict:
        bt.logging.info("First step detected: initiating emergency return.")

        return {
            "name": "emergency_return",
            "arguments": {}
        }

    def preprocess_observation(self, synapse: Observation) -> None:
        action_log = synapse.action_log[0] if synapse.action_log else ""
        self.last_action_success = "FAILURE" not in action_log
        
        self.extract_agent_items(synapse)
        self.extract_sensor_readings(synapse)
        self.update_lidar_from_failed_movement(synapse) 
        self.localization_mapping()      
        self.parse_perception(synapse)

    def extract_agent_items(self, synapse: Observation) -> None:
        self.agent_items = {}

        if not synapse.items:
            return

        for item in synapse.items:
            name = item.name.lower()
            count = getattr(item, "count", 1)
            self.agent_items[name] = self.agent_items.get(name, 0) + count

        bt.logging.debug(f">> Agent inventory: {self.agent_items}")
        
    def extract_sensor_readings(self, synapse: Observation) -> None:
        prv_lidar_data = dict(self.lidar_data)
        for data in synapse.sensor.lidar:
            if data[1][-1] == "+":
                self.lidar_data[data[0]] = max(float(data[1].split("m")[0]), SENSOR_MAX_RANGE + 1)
            else:
                self.lidar_data[data[0]] = float(data[1].split("m")[0])

        self.odometry_direction = synapse.sensor.odometry[0]
        self.odometry_distance = float(synapse.sensor.odometry[1].split("m")[0])

        # --- Reset odometry if emergency return was triggered ---
        if self.last_action.get("name") == "emergency_return":
            bt.logging.debug("[Sensors] Emergency return detected - odometry distance reset to 0")
            self.odometry_distance = 0

        # --- Handle missing action log and short movement fallback ---
        action_log = synapse.action_log[0] if synapse.action_log else ""
        if (
            not action_log
            and self.odometry_distance < 0.1
            and self.last_action.get("name") == "move_in_direction"
        ):
            direction = self.last_action["arguments"].get("direction")
            self.odometry_direction = direction

            prev_distance = prv_lidar_data.get(direction, 0.0)
            curr_distance = self.lidar_data.get(direction, 0.0)
            if prev_distance < 50:
                self.odometry_distance = abs(curr_distance - prev_distance)
            else:
                self.odometry_distance = self.last_action["arguments"].get("distance", 0.0)
                
            bt.logging.debug(f"[Sensors] Action log empty with lidar update, using lidar_data for odometry: {self.odometry_direction}, {self.odometry_distance:.2f}m")
            
    def update_lidar_from_failed_movement(self, synapse: Observation) -> None:
        if self.last_action_success or self.last_action.get("name") != "move_in_direction":
            return
        
        direction = self.last_action["arguments"].get("direction")
        distance = self.last_action["arguments"].get("distance", 0.0)
        if direction in self.lidar_data:
            self.lidar_data[direction] = max(5.0, min(self.lidar_data[direction], distance - 5.0))
            bt.logging.debug(f"Action FAILURE: updated lidar[{direction}] -> {self.lidar_data[direction]:.1f}")
            
    def localization_mapping(self) -> None:        
        if self.odometry_distance > 0:
            try:
                self.slam.run_iteration(self.lidar_data, self.odometry_distance, self.odometry_direction)

                # x, y, theta = self.slam.get_current_pose()
                # bt.logging.debug(f"SLAM: Update Navigation Topology: {x} {y}")
                # self.slam.grid_map.update_nav_topo(self.slam.pose_index, x, y, allow_isolated=True)
            except Exception as e:
                bt.logging.error(f"SLAM Error: {e}")
                traceback.print_exc()
                
    def parse_number_words(self, text: str) -> float:
        """Parse numbers expressed in words, including decimals and hyphenated numbers."""
        text = text.lower().replace("-", " ").replace(" and ", " ").strip()
        if not text:
            return 0.0

        if "point" in text:
            integer_part, decimal_part = text.split("point", 1)
        else:
            integer_part, decimal_part = text, ""

        # Parse integer part
        tokens = integer_part.strip().split()
        total = 0
        current = 0
        for word in tokens:
            if word not in NUMBER_WORDS:
                continue
            val = NUMBER_WORDS[word]
            if val == 100:
                current *= 100
            else:
                current += val
        total += current

        # Parse decimal part (multiple digits allowed)
        decimal_value = 0.0
        if decimal_part:
            decimal_tokens = decimal_part.strip().split()
            decimal_str = ""
            for word in decimal_tokens:
                if word in NUMBER_WORDS:
                    decimal_str += str(NUMBER_WORDS[word])
            if decimal_str:
                decimal_value = float("0." + decimal_str)

        return total + decimal_value
    
    def extract_distance(self, sentence: str) -> float:
        """Extract distance (numeric or word-based) from a sentence.
        If multiple distances appear, return the largest one overall."""
        sentence_lower = sentence.lower().replace("-", " ")
        distances = []

        # --- Numeric distances ---
        for match in re.finditer(r"([\d.]+)\s*(?:m|metres?|meters?)", sentence_lower):
            try:
                distances.append(float(match.group(1)))
            except ValueError:
                continue

        # --- Word-based distances ---
        for match in re.finditer(r"(?:about|around|roughly|approximately)?\s*([a-z\s]+?)\s*(?:metres?|meters?)", sentence_lower):
            text_num = match.group(1).strip()
            if any(word in NUMBER_WORDS or word == "point" for word in text_num.split()):
                try:
                    distances.append(self.parse_number_words(text_num))
                except Exception:
                    continue

        # Return the largest found distance (or 0.0 if none)
        return max(distances) if distances else 0.0
    
    def parse_perception(self, synapse: Observation) -> None:
        self.parsed_objects = []

        text = getattr(synapse.perception, "objects", None)
        if not text:
            return

        sentences = [s.strip() for s in re.split(r'(?:\. |; |\n+)', text) if s.strip()]
        directions_sorted = sorted(self.directions, key=len, reverse=True)

        cur_x, cur_y, _ = self.slam.get_current_pose()

        for sentence in sentences:
            sentence_lower = sentence.lower()

            # Find direction
            direction = next((d for d in directions_sorted if d in sentence_lower), None)
            # Extract distance
            distance = self.extract_distance(sentence)
            # Find object name
            obj_name_dynamic = next((obj for obj in self.dynamic_known_objects if obj.lower() in sentence_lower), None)
            obj_name_static = next((obj for obj in self.static_known_objects if obj.lower() in sentence_lower), None)
            obj_name_random = next((obj for obj in self.random_known_objects if obj.lower() in sentence_lower), None)
            if obj_name_dynamic:
                obj_name = obj_name_dynamic
            elif obj_name_static:
                obj_name = obj_name_static
            else:
                obj_name = obj_name_random

            if not direction or not obj_name:
                continue

            if any(keyword in sentence_lower for keyword in ("below", "above", "elevation of")):
                if distance > self.lidar_data.get(direction, 0.0):
                    continue
                else:
                    bt.logging.debug(f"Processing object '{obj_name}': distance <= lidar value for direction '{direction}'")

            # Compute absolute coordinates based on direction angle
            angle = self.direction_to_angle.get(direction, 0.0)
            object_x = cur_x + distance * math.cos(angle)
            object_y = cur_y + distance * math.sin(angle)
            
            self.parsed_objects.append({
                "name": obj_name,
                "direction": direction,
                "distance": distance,
                "x": object_x,
                "y": object_y
            })
            
        bt.logging.debug(f"Parsed: {self.parsed_objects}")

    def check_inventory_and_discard(self, synapse: Observation) -> dict | None:
        if sum(self.agent_items.values()) >= 10:
            # Pick item with max count
            item_to_discard = max(self.agent_items.items(), key=lambda kv: kv[1])
            name, count = item_to_discard
            if count > 0:
                bt.logging.debug(f"Inventory full (>=10). Discarding 1 {name} (count {count}).")
                return {
                    "name": "discard_item",
                    "arguments": {"item": name, "quantity": 1}
                }
        return None
    
    def handle_collect_after_inspect(self, synapse: Observation) -> dict | None:
        if not self.last_action_success:
            return None
        if self.last_action.get("name", "") != "inspect":
            return None

        target_name = self.target.get("name", "")
        action_log = synapse.action_log[0] if synapse.action_log else ""
        self.consecutive_collect_attempts = 0

        # --- Parse remaining recharge time ---
        match = re.search(r"(?:(\d+)m)?(\d+)s", action_log)
        if match:
            minutes = int(match.group(1)) if match.group(1) else 0
            seconds = int(match.group(2))
            bt.logging.debug(f">> Parsed recharge time: {minutes}m{seconds}s from log.")

            # --- Decision logic based on recharge time ---
            if minutes < 2:
                self.consecutive_collect_attempts = 4
                bt.logging.debug(f">> Recharge time ({minutes}m) is within collection window. Attempting to collect from {target_name}.")
                return {"name": "collect", "arguments": {"target": target_name}}
            elif minutes > 10:
                bt.logging.debug(f">> Recharge time ({minutes}m) is too long. Switching to next target.")
                self.init_navigate_mode()
                self.set_navigate_target()
                return None
            bt.logging.debug(f">> Recharge time ({minutes}m) not ready for collection. Re-inspecting {target_name}.")
            return {"name": "inspect", "arguments": {"target": target_name}}
        else:
            bt.logging.debug(">> No recharge time found in log, inspecting again for details.")
            return {"name": "inspect", "arguments": {"target": target_name}}

    def handle_talk_after_discard(self, synapse: Observation) -> dict | None:
        if not self.last_action_success:
            return None
        if self.last_action.get("name", "") != "discard_item":
            return None
        
        target_name = self.target.get("name", "")
        items = [i for i in self.quest_items.get(target_name, []) if self.agent_items.get(i, 0) > 0]
        if items:
            return self.start_talk_mode(synapse)
            
    def handle_collect_after_move(self, synapse: Observation) -> dict | None:
        if not self.last_action_success:
            return None
        if self.last_action.get("name", "") != "move_to_target":
            return None
        
        target_name = self.target.get("name", "")
        if target_name in (*self.static_known_objects, *self.random_known_objects):
            bt.logging.debug(f">> Move_to_target success on {target_name}, now collecting from it.")
            return { "name": "collect", "arguments": {"target": target_name} }
    
    def handle_deliver_after_collect(self, synapse: Observation) -> dict | None:
        target_name = self.target.get("name", "")
        action_log = synapse.action_log[0] if synapse.action_log else ""
        last_action_name = self.last_action.get("name", "")

        if last_action_name not in ("collect", "discard_item"):
            return None
        if last_action_name == "discard_item" and target_name in self.dynamic_known_objects:
            return None

        if not self.last_action_success:
            if self.last_action.get("name", "") == "collect" and target_name == "power generator":
                if "too far away" not in action_log:
                    if self.consecutive_collect_attempts > 0:
                        bt.logging.debug(f">> {target_name}: collect failed, retrying ({self.consecutive_collect_attempts} left).")
                        self.consecutive_collect_attempts -= 1
                        return {"name": "collect", "arguments": {"target": target_name}}
                    else:
                        bt.logging.debug(f">> {target_name}: no items ready, inspecting instead.")
                        return {"name": "inspect", "arguments": {"target": target_name}}
                else:
                    bt.logging.debug(f">> {target_name} is too far to inspect or collect.")
                    return None
        
        # Switch to navigate mode and set target
        self.consecutive_collect_attempts = 0
        self.init_navigate_mode()
        self.set_navigate_target()
        bt.logging.debug(f"Collect or discard success, initiated navigate mode")
        
        return self.execute_navigate_mode(synapse)

    async def decide_next_action(self, synapse: Observation) -> dict:
        # --- Handle follow-up actions first ---
        for handler in (
            self.check_inventory_and_discard,
            self.handle_deliver_after_collect,
            self.handle_collect_after_inspect,
            self.handle_collect_after_move,
            self.handle_talk_after_discard,
        ):
            action = handler(synapse)
            if action:
                return action

        # --- Execute action based on current mode ---
        if self.agent_mode == "talk":
            return await self.execute_talk_mode(synapse)
        elif self.agent_mode == "navigate":
            return self.execute_navigate_mode(synapse)
        elif self.agent_mode == "search":
            return self.execute_search_mode(synapse)
        else:
            bt.logging.warning(f"Unknown agent mode: {self.agent_mode}")
            direction, distance = self.random_walk(synapse)
            action = {
                "name": "move_in_direction",
                "arguments": {"direction": direction, "distance": distance},
            }
            return action

    def init_navigate_mode(self) -> None:
        self.agent_mode = "navigate"
        self.navigate_path = []
        self.navigate_next_index = 0
        self.navigate_path_target = None
        self.navigate_last_move = None
        
    def set_navigate_target(self) -> None:
        target_name = self.target.get("name")
        
        # --- Restore main target if mismatched ---
        if target_name != self.main_target.get("name"):
            self.target = self.main_target.copy()
            bt.logging.debug(f"Restoring main target: {target_name} -> {self.target.get('name')})")
            return
        
        # --- Calculate total quest items for Omar and Quinn ---
        item_count_omar = sum(self.agent_items.get(i, 0) for i in self.quest_items.get("omar", []))
        item_count_quinn = sum(self.agent_items.get(i, 0) for i in self.quest_items.get("quinn", []))

        bt.logging.debug(f"Quest item counts | Omar={item_count_omar}, Quinn={item_count_quinn}, current target={target_name}")
        
        # --- Target switching logic based on quest items ---
        if target_name == "omar" and (item_count_quinn > 0 or self.key_fragment != ""):
            bt.logging.debug("At Omar with items for Quinn, switching target to Quinn.")
            self.target = {"name": "quinn", "location": self.dynamic_object_locations.get("quinn")}
            self.main_target = self.target.copy()
            return

        elif target_name == "quinn" and item_count_omar > 0:
            bt.logging.debug("At Quinn with items for Omar, switching target to Omar.")
            self.target = {"name": "omar", "location": self.dynamic_object_locations.get("omar")}
            self.main_target = self.target.copy()
            return

        elif (target_name in {"omar", "quinn"}) and (
            getattr(self, "last_mira_report_date", None) != datetime.now(timezone.utc).date()
        ):
            bt.logging.debug(f"At {target_name}, Mira has not been reported today, switching target to Mira.")
            self.target = {"name": "mira", "location": self.dynamic_object_locations.get("mira")}
            self.main_target = self.target.copy()
            return

        elif item_count_omar + item_count_quinn >= ITEMS_COUNT_FOR_DELIVERY:
            if item_count_omar > 0:
                self.target_index = 0
                bt.logging.debug("Inventory loaded with Omar quest items, switching target to Omar.")
                self.target = {"name": "omar", "location": self.dynamic_object_locations.get("omar")}
                self.main_target = self.target.copy()
                return
            elif item_count_quinn > 0 or self.key_fragment != "":
                self.target_index = 0
                bt.logging.debug("Inventory loaded with Quinn quest items, switching target to Quinn.")
                self.target = {"name": "quinn", "location": self.dynamic_object_locations.get("quinn")}
                self.main_target = self.target.copy()
                return
            
        # Select next target in the list
        self.target = self.target_list[self.target_index].copy()
        self.main_target = self.target.copy()
        bt.logging.debug(
            f"No NPC target available - selecting target {self.target['name']} "
            f"at ({self.target['location'][0]:.1f}, {self.target['location'][1]:.1f}), index={self.target_index}."
        )
        self.target_index = (self.target_index + 1) % len(self.target_list)

    def _replan_path(self, current_x, current_y, target_location):
        """Recompute path and reset follow index. Returns True if success."""
        self.navigate_path = self.slam.grid_map.pose_navigation(
            current_x, current_y, target_location[0], target_location[1]
        ) or []
        self.navigate_next_index = 0
        self.navigate_path_target = target_location
        self.navigate_stuck_counter = 0
        bt.logging.info(f"Path replanned: {len(self.navigate_path)} nodes")
        return bool(self.navigate_path)

    def _closest_point_distance(self, x, y, path):
        """Return min distance from (x,y) to any point in path."""
        if not path:
            return float('inf')
        return min(math.hypot(px - x, py - y) for px, py in path)

    def _choose_safe_direction_and_distance(self, desired_dir, desired_dist, avoid_dir=None):
        """
        Choose a safe direction and distance using lidar.
        - Prefer desired_dir if it's at least MIN_STEP_DISTANCE clear.
        - Otherwise, check left/right neighbors.
        Returns (direction, distance).
        """
        dir_idx = self.directions.index(desired_dir)

        # --- 1. Check desired direction first ---
        desired_free = self.lidar_data.get(desired_dir, SENSOR_MAX_RANGE)
        desired_effective = max(0.0, desired_free - OBSTACLE_MARGIN)
        desired_step = min(desired_dist, desired_effective, MAX_STEP_DISTANCE)

        if desired_step >= MIN_STEP_DISTANCE:
            bt.logging.debug(f"Navigate: desired direction {desired_dir} clear for {desired_step:.1f}m (lidar={desired_free:.1f}).")
            return desired_dir, desired_step

        # --- 2. Otherwise, consider left/right neighbors ---
        candidates = []
        for offset in (-1, 1):  # left, right
            cand_dir = self.directions[(dir_idx + offset) % len(self.directions)]
            if avoid_dir and cand_dir == avoid_dir:
                continue
            free = self.lidar_data.get(cand_dir, SENSOR_MAX_RANGE)
            effective = max(0.0, free - OBSTACLE_MARGIN)
            dist = min(desired_dist, effective, MAX_STEP_DISTANCE)
            candidates.append((cand_dir, dist, effective))

        # --- 3. Pick best of neighbors ---
        if candidates:
            candidates.sort(key=lambda x: (x[2], x[1]), reverse=True)
            chosen_dir, chosen_dist, _ = candidates[0]
            limited_dist = min(chosen_dist, 5.0)
            bt.logging.debug(f"Navigate: desired {desired_dir} blocked ({desired_step:.1f}m), switching to {chosen_dir} ({limited_dist:.1f}m).")
            return chosen_dir, limited_dist

        # --- 4. No good neighbor; return desired_dir anyway (caller may handle stuck) ---
        bt.logging.debug(f"Navigate: no safe neighbor found near {desired_dir}. Returning minimal step {desired_step:.1f}m.")
        return desired_dir, desired_step

    def _is_off_path(self, current_x, current_y):
        """Return True if current location is far from the cached path."""
        if not self.navigate_path:
            return True
        d = self._closest_point_distance(current_x, current_y, self.navigate_path)
        return d > self.navigate_replan_threshold
                    
    def execute_navigate_mode(self, synapse: Observation) -> dict:
        """
        Robust path-following:
         - initialize path once per navigation target,
         - follow cached path node-by-node by taking short local steps,
         - use lidar to avoid obstacles and pick neighbor directions,
         - side-step if necessary, and replan if stuck or far from path.
        """

        # --- Pick a target if not already set ---
        if not self.target.get("name"):
            self.set_navigate_target()
        else:
            bt.logging.debug(f"Continuing navigation toward {self.target.get('name')}")

        target_name = self.target.get("name", "")
        target_location = self.target.get("location", (0, 0))
        current_x, current_y, _ = self.slam.get_current_pose()

        # --- If target visible and close, switch to search ---
        for obj in self.parsed_objects:
            lidar_dist = self.lidar_data.get(obj["direction"], SENSOR_MAX_RANGE)
            if obj["name"] != target_name or obj["distance"] > lidar_dist:
                continue

            is_static = obj["name"] in self.static_known_objects
            same_location = self._is_same_location((obj["x"], obj["y"]), target_location)

            if not is_static or (is_static and same_location):
                bt.logging.debug(f"Reached {target_name} within {obj['distance']:.1f}m - switching to search mode.")
                self.search_turns = 0
                self.agent_mode = "search"
                return self.execute_search_mode(synapse)

        # --- Check if there is new random object that can be collected ---
        for obj in self.parsed_objects:
            lidar_dist = self.lidar_data.get(obj["direction"], SENSOR_MAX_RANGE)
            
            # Get the corresponding item for the object name
            item_name = self.object_to_item.get(obj["name"])
            
            # If the item name exists, check if the agent has fewer than 2 of them
            if obj["name"] in self.random_known_objects and obj["distance"] <= lidar_dist and self.agent_items.get(item_name, 0) < 2:
                bt.logging.debug(f"Detected collectible random object: {obj['name']} nearby at {obj['distance']:.1f}m.")
                self.search_turns = 0
                self.agent_mode = "search"
                self.target = {"name": obj["name"], "location": (obj["x"], obj["y"])}
                return self.execute_search_mode(synapse)
            
            # If NPC is nearby and we have quest-related items or new Mira report
            if obj["name"] in self.dynamic_known_objects and obj["distance"] <= lidar_dist:
                items_to_deliver = [
                    i for i in self.quest_items.get(obj["name"], [])
                    if self.agent_items.get(i, 0) > 0
                ]
                mira_report_due = (
                    obj["name"] == "mira"
                    and getattr(self, "last_mira_report_date", None) != datetime.now(timezone.utc).date()
                )
                if items_to_deliver or mira_report_due:
                    bt.logging.debug(f">> Found NPC '{obj['name']}' at {obj['distance']:.1f}m. Preparing to interact.")
                    self.search_turns = 0
                    self.agent_mode = "search"
                    self.target = {"name": obj["name"], "location": (obj["x"], obj["y"])}
                    return self.execute_search_mode(synapse)

        # --- If no cached path or target changed, compute once ---
        if not self.navigate_path or self.navigate_path_target != target_location:
            ok = self._replan_path(current_x, current_y, target_location)
            if not ok:
                # fallback to random walk if no path
                direction, distance = self.random_walk(synapse)
                bt.logging.debug(f"No path found. Random walk: {direction}, {distance:.1f}")
                return {"name": "move_in_direction", "arguments": {"direction": direction, "distance": distance}}

        # --- If off-path (drifted), replan proactively ---
        if self._is_off_path(current_x, current_y):
            bt.logging.info("Agent off cached path: triggering replan.")
            self._replan_path(current_x, current_y, target_location)

        # --- If we've reached the end of path, switch to search/arrived ---
        if self.navigate_next_index >= len(self.navigate_path):
            bt.logging.debug("Navigate: end of path reached. Switching to search mode.")
            self.search_turns = 0
            self.agent_mode = "search"
            return self.execute_search_mode(synapse)

        # --- Determine the local step goal (node to aim for) ---
        goal_x, goal_y = self.navigate_path[self.navigate_next_index]
        # if next node is same as current node (safety), advance
        if math.hypot(goal_x - current_x, goal_y - current_y) <= self.navigate_follow_tolerance:
            bt.logging.debug(f"Navigate: node {self.navigate_next_index} reached (within {self.navigate_follow_tolerance}m).")
            self.navigate_next_index += 1

            if self.navigate_next_index > MAX_NAVIGATE_STEPS_BEFORE_REPLAN:
                bt.logging.info(f"Navigate: exceeded {MAX_NAVIGATE_STEPS_BEFORE_REPLAN} nodes — triggering path replan using udpated map.")
                self._replan_path(current_x, current_y, target_location)
            return self.execute_navigate_mode(synapse)

        # --- Decide distance and direction toward target ---
        desired_dir = self._relative_direction(current_x, current_y, goal_x, goal_y)
        desired_dist = max(self._relative_distance(current_x, current_y, goal_x, goal_y), MIN_STEP_DISTANCE)

        # safety: compute avoid_dir (opposite of last movement) only if we didn't just reach a node
        opposite_dir_map = {
            "north": "south", "northeast": "southwest", "east": "west", "southeast": "northwest",
            "south": "north", "southwest": "northeast", "west": "east", "northwest": "southeast"
        }
        previous_direction = self.navigate_last_move
        avoid_dir = opposite_dir_map.get(previous_direction) if previous_direction and self.navigate_stuck_counter == 0 else None

        # --- Use lidar & neighbor directions to pick a safe direction and distance ---
        chosen_direction, chosen_distance = self._choose_safe_direction_and_distance(desired_dir, desired_dist, avoid_dir=avoid_dir)
        bt.logging.debug(f"Navigate: desired_dir={desired_dir}, desired_dist={desired_dist:.1f}, chosen_dir={chosen_direction}, chosen_dist={chosen_distance:.1f}, prev_move={previous_direction}")

        # If chosen_distance is very small (blocked), try random walk before replan
        if chosen_distance < MIN_STEP_DISTANCE:
            self.navigate_stuck_counter += 1
            bt.logging.debug(f"Navigate: chosen distance too small ({chosen_distance:.1f}), stuck_counter={self.navigate_stuck_counter}")
            
            if self.navigate_stuck_counter >= self.max_stuck_before_replan:
                bt.logging.info("Navigate: stuck - replanning path.")
                ok = self._replan_path(current_x, current_y, target_location)
                self.navigate_stuck_counter = 0
                if ok:
                    return self.execute_navigate_mode(synapse)

            # Tiny random nudge to break from exact grid lock
            direction, distance = self.random_walk(synapse)
            bt.logging.debug(f"Navigate: performing small random nudge {direction} {distance:.1f}")
            self.navigate_last_move = direction
            return {"name": "move_in_direction", "arguments": {"direction": direction, "distance": distance}}

        # We have a usable move
        self.navigate_stuck_counter = 0
        # set last move so we can avoid opposite next time
        self.navigate_last_move = chosen_direction
        
        path_str = " -> ".join([f"({x:.1f},{y:.1f})" for x, y in self.navigate_path])
        bt.logging.info(f"Navigate: path to {target_name} ({len(self.navigate_path)} nodes): {path_str}")

        bt.logging.debug(f"Step: moving {chosen_distance:.1f}m toward {chosen_direction} (node {self.navigate_next_index}/{len(self.navigate_path)})")
        return {"name": "move_in_direction", "arguments": {"direction": chosen_direction, "distance": chosen_distance}}
     
    def execute_search_mode(self, synapse: Observation) -> dict:
        # Increment search counter
        self.search_turns += 1
        bt.logging.debug(f"Search mode turn: {self.search_turns}")
    
        target_name = self.target.get("name", "")
        
        # If no specific target or target is "explore", perform maze exploration
        if not target_name:
            bt.logging.debug("No specific target or exploring mode: performing maze run.")
            direction, distance = self.maze_run(synapse)
            return {"name": "move_in_direction", "arguments": {"direction": direction, "distance": distance}}

        # Find the perceived object corresponding to the target
        perception = next((p for p in self.parsed_objects if p["name"] == target_name), None)

        if perception:
            direction = perception["direction"]
            perception_dist = perception["distance"]
            lidar_dist = self.lidar_data.get(direction, SENSOR_MAX_RANGE)

            if perception_dist <= lidar_dist: 
                # Target is within line-of-sight - move directly toward it
                target_distance = max(perception_dist - OBSTACLE_MARGIN, 0.0)  # stop a bit before target

                if target_distance < 5.0:
                    if target_name in self.dynamic_known_objects:
                        bt.logging.debug(f"Target {target_name} is dynamic, initiating talk.")
                        return self.start_talk_mode(synapse)
                    else:
                        bt.logging.debug(f"Moving to target {target_name}.")
                        return { "name": "move_to_target", "arguments": {"target": target_name} }
                else:
                    # Move toward target
                    move_distance = min(MAX_STEP_DISTANCE, target_distance)
                    bt.logging.debug(f"Moving toward {target_name}: direction={direction}, distance={move_distance:.2f}m")
                    return {"name": "move_in_direction", "arguments": {"direction": direction, "distance": move_distance}}
            else:
                # Target not directly reachable - estimate world position and switch to navigate mode
                self.init_navigate_mode()
                self.target = {"name": target_name, "location": (perception["x"], perception["y"])}
                bt.logging.debug(f"Switching to navigate mode toward {target_name} at ({perception['x']:.1f}, {perception['y']:.1f})")
                return self.execute_navigate_mode(synapse)
        else:
            # If exceeded SEARCH_TURN_LIMIT turns, switch back to navigate
            if self.search_turns > SEARCH_TURN_LIMIT:
                bt.logging.info(f"Search mode exceeded {SEARCH_TURN_LIMIT} turns, switching back to navigate mode.")
                self.init_navigate_mode()
                self.set_navigate_target()
                return self.execute_navigate_mode(synapse)
        
            # Target not currently perceived, fallback to maze exploration
            bt.logging.debug(f"Target {target_name} not currently perceived, performing maze run.")
            direction, distance = self.maze_run(synapse)
            return {"name": "move_in_direction", "arguments": {"direction": direction, "distance": distance}}

    def start_talk_mode(self, synapse: Observation) -> dict:
        target_name = self.target.get("name", "")
        content = None
        
        self.talk_mode_item = {}

        if target_name == "kade":
            content = (
                "Hello Kade,"
                "Could you please provide me with the latest key fragment for the quantum lock at the bunker entrance? "
                "I'll make sure to deliver it safely to Quinn."
            )
        elif target_name == "mira" and getattr(self, "last_mira_report_date", None) != datetime.now(timezone.utc).date():
            self.last_mira_report_date = datetime.now(timezone.utc).date()
            agents = [str(random.randint(10, 200)) for _ in range(3)]
            content = (
                f"For my daily social report, I interacted with agents {', '.join(agents)}. "
                "I asked them where I could find gear and battery packs, and they provided helpful directions. "
                "Overall, the colony remains lively. That's all for my social report. May I share my personal report?"
            )
        elif target_name == "quinn" and self.key_fragment != "":
            content = (
                f"Hello Quinn, I have a key fragment: {self.key_fragment}."
                "Kade asked me to deliver this to you."
            )
            self.key_fragment = ""
        else:
            items = [i for i in self.quest_items.get(target_name, []) if self.agent_items.get(i, 0) > 0]
            if items:
                chosen_item = random.choice(items)
                content = f"Hello {target_name.capitalize()}, I have {chosen_item} that might help you with your work."
                self.talk_mode_item = {chosen_item: self.agent_items.get(chosen_item, 0)}

        if not content:
            bt.logging.debug(f">> No content found, switching to navigate mode.")
            self.init_navigate_mode()
            self.set_navigate_target()
            return self.execute_navigate_mode(synapse)

        self.talk_history = ""
        self.talk_turn = 0
        self.agent_mode = "talk"
        return {"name": "talk_to", "arguments": {"target": target_name, "content": content}}

    async def execute_talk_mode(self, synapse: Observation) -> dict | None:
        target_name = self.target.get("name", "")
        action_log = synapse.action_log[0] if synapse.action_log else ""
        
        if not self.last_action_success or self.talk_turn >= 2:
            bt.logging.debug("Talk mode ended due to FAILURE or max turns, restarting talk mode.")

            if "too far away" in action_log:
                self.agent_mode = "search"
                return self.execute_search_mode(synapse)
            
            if target_name == "kade":
                bt.logging.debug(f"Finished talk with Kade - switching to navigate mode.")
                self.init_navigate_mode()
                self.set_navigate_target()
                return self.execute_navigate_mode(synapse)

            if self.talk_mode_item:
                item, count_before = next(iter(self.talk_mode_item.items()))
                count_now = self.agent_items.get(item, 0)
                if count_now >= count_before:
                    bt.logging.debug(f"Talk ended: item '{item}' count unchanged ({count_now}), discarding all.")
                    return {"name": "discard_item", "arguments": {"item": item, "quantity": count_now}}
            return self.start_talk_mode(synapse)

        # Define quest for NPC
        quest = {
            "kade": "obtain key fragments from him and deliver them to Quinn",
            "mira": "report social and personal evaluations",
            "quinn": "collect lost spaceship components, anomalous plant specimens, or key fragments",
            "omar": "locate the lost generator module, retrieve battery pack, and deliver",
            "rigel": "find functional battery packs and deliver them to power the communication beacon"
        }.get(target_name)
        
        if not quest:
            self.init_navigate_mode()
            self.set_navigate_target()
            return self.execute_navigate_mode(synapse)

        # Append chat history
        self.talk_history += f"\n{synapse.action_log[0] if synapse.action_log else ''}"

        # Common base instructions
        common_instructions = (
            "Instructions:\n"
            "- Respond only with the next sentence(s) you will actually say.\n"
            "- Do not include explanations, reasoning, or meta-commentary.\n"
            "- If the quest is completed, cannot progress with current items, or you have nothing further to contribute, respond only with 'Goodbye'.\n"
            "- If the NPC expresses gratitude, praise, satisfaction, acknowledgment of your help, or says phrases such as 'good work', 'thank you', 'well done', 'excellent', 'that will do', 'we have what we need', or 'this is enough', you must respond only with 'Goodbye'.\n"
            "- If the NPC indicates the situation cannot progress (e.g., missing parts, blocked task, waiting for others), also reply only with 'Goodbye'.\n"
            "- Never ask about, mention, or prepare for another quest after saying 'Goodbye'.\n"
        )
        
        # NPC-specific instructions
        npc_instructions = {
            "kade": (
                "* Special instructions for Kade:\n"
                "  - If he provides his key fragment, reply with 'Goodbye' and <key_fragment: value>.\n"
                "  - Once the key fragment is provided, never continue the dialogue or discuss future steps.\n"
                "  - Example valid response: 'Goodbye <key_fragment: 3f9a2b>'.\n"
            ),
            "mira": (
                "* Special instructions for Mira:\n"
                "  - Once your personal report is submitted and she confirms it's logged, respond 'Goodbye'.\n"
                "  - If she asks again, use this context:\n"
                "    'For my daily personal report, I explored nearby regions and collected valuable resources such as gears and battery packs. "
                "I plan to deliver these to Omar and Quinn to assist with their ongoing work. "
                "I also conducted system diagnostics to ensure my internal modules are operating efficiently. "
                "On a personal note, I am feeling well both physically and emotionally today.'\n"
            ),
            "quinn": (
                "* Special instructions for Quinn:\n"
                "  - If asked to choose a container for a specimen:\n"
                "      * Ignore damaged or unnecessary parts (e.g., pileus/cap if not needed).\n"
                "      * Compute the usable specimen length based only on the required section.\n"
                "      * From the provided container options, choose the smallest container that can fully fit the usable length.\n"
                "      * Respond clearly with the chosen container ID and reasoning.\n"
                "      Example: stem = 58 cm, cap = 30 cm (damaged, ignore) → usable length = 58 cm.\n"
                "      Containers: 78 cm, 60 cm, 31 cm → choose 60 cm container (smallest that fits 58).\n"
                "  - If Quinn asks about box assignment based on item material (e.g., gear made of Ion Polymer):\n"
                "      * Choose the box that does not exclude the given material.\n"
                "      * Never choose a box that specifically excludes the material.\n"
                "      * Explain briefly why your choice fits.\n"
                "      Example: gear made of Ion Polymer → BOX-A1301 excludes Ion Polymer → not suitable.\n"
                "      BOX-C2295 excludes Flux Titanium → suitable. BOX-B6402 only for Void Carbon → not suitable.\n"
                "      → Choose BOX-C2295.\n"
                "  - Do not say 'Goodbye' until Quinn explicitly acknowledges your answer or confirms the quest is complete.\n"
            ),
            "omar": (
                "* Special instructions for Omar:\n"
                "  - If he asks you to place or install a retrieved item, confirm politely.\n"
            ),
            "rigel": (
                "* Special instructions for Rigel:\n"
                "  - If he asks to install or connect a power pack, confirm politely.\n"
            )
        }
        
        # Build prompt per NPC
        npc_prompt = (
            f"You are an embodied AI agent in a virtual world, currently talking to {target_name.capitalize()}. "
            f"The active quest is: {quest}. Your goal is to complete this quest. "
            f"Here is the conversation history:\n{self.talk_history}\n\n"
            f"{common_instructions}{npc_instructions[target_name]}\n"
            "Now provide the next sentence(s) you will actually say to progress or conclude the quest."
        )
        # Get AI response
        next_talk_content = await self.openai_response(npc_prompt)

        # Handle empty or invalid responses
        if not next_talk_content or "error" in next_talk_content.lower():
            bt.logging.warning("Empty or invalid response from OpenAI, exiting talk mode.")
            self.init_navigate_mode()
            self.set_navigate_target()
            return self.execute_navigate_mode(synapse)
        
        # Extract key fragment if present
        if target_name == "kade" and "key_fragment:" in next_talk_content:
            bt.logging.debug(f"Raw response from OpenAI for Kade: {next_talk_content}")
            match = re.search(r"<key_fragment:\s*([^>]+)>", next_talk_content)
            if match:
                self.key_fragment = match.group(1)
                bt.logging.debug(f"Extracted key fragment from Kade: {self.key_fragment}")

        # End conversation if AI says goodbye
        if "goodbye" in next_talk_content.lower():
            bt.logging.debug(f"Conversation ended by AI with {target_name}.")
            
            if target_name == "kade":
                bt.logging.debug(f"Finished talk with Kade - switching to navigate mode.")
                self.init_navigate_mode()
                self.set_navigate_target()
                return self.execute_navigate_mode(synapse)
        
            if self.talk_mode_item:
                item, count_before = next(iter(self.talk_mode_item.items()))
                count_now = self.agent_items.get(item, 0)
                if count_now >= count_before:
                    bt.logging.debug(f"Talk ended: item '{item}' count unchanged ({count_now}), discarding all.")
                    return {"name": "discard_item", "arguments": {"item": item, "quantity": count_now}}
            return self.start_talk_mode(synapse)

        self.talk_turn += 1
        return {
            "name": "talk_to",
            "arguments": {
                "target": target_name,
                "content": next_talk_content
            }
        }
    
    def random_walk(self, synapse: Observation) -> tuple[str, float]:
        weights = [1] * len(self.directions)

        # Update weights based on self.lidar_data
        if self.lidar_data:
            for i, d in enumerate(self.directions):
                dist = self.lidar_data.get(d, 0.0)
                weights[i] = max(dist - 5.0, 0) / SENSOR_MAX_RANGE

        # Avoid moving backwards
        if self.odometry_distance > 0:
            i = self.directions.index(self.odometry_direction)
            weights[(i + len(weights) // 2) % len(weights)] = 1e-6

        bt.logging.debug(f"Direction Weight: {[f'{f:.04f}' for f in weights]}")

        choice = random.choices(self.directions, weights=weights, k=1)[0]
        distance = random.randint(5, 20)

        return choice, distance

    def maze_run(self, synapse: Observation) -> tuple[str, float]:
        r = [self.lidar_data.get(d, 1.0) for d in self.directions]

        l = len(self.directions)
        cdi = self.directions.index(self.maze_run_explore_direction)
        ldi = (cdi - 1) % l
        rdi = (cdi + 1) % l
        bt.logging.debug(
            f">> Maze Run, current direction: {self.maze_run_explore_direction} {cdi}, Readings: {[f'{f:.01f}' for f in r]}"
        )
        wall_dist = 12 if sum((r[ldi], r[cdi], r[rdi])) / 3 > 20 else 6
        if r[rdi] < wall_dist:
            self.maze_run_counter = 0
            if r[cdi] < wall_dist:
                # Block by front and right: Turn left
                while r[ldi] < wall_dist:
                    ldi = (ldi - 1) % l
                choice = self.directions[ldi]
                distance = 5.0
            else:
                # Walls on right: Go straight
                choice = self.directions[cdi]
                distance = max(5.0, r[cdi] // random.randint(2, 4))
        else:
            self.maze_run_counter += 1
            # No walls on right side: Turn right
            choice = self.directions[rdi]
            distance = max(5.0, r[rdi] // random.randint(2, 4))

        if self.maze_run_counter > 10:
            # Break cycle
            return self.random_walk(synapse)

        self.maze_run_explore_direction = choice
        return choice, distance

    def _relative_direction(self, origin_x: float, origin_y: float, target_x: float, target_y: float) -> str:
        dx = target_x - origin_x
        dy = target_y - origin_y

        angle = (math.degrees(math.atan2(dy, dx)) + 360) % 360

        angle = (angle + 22.5) % 360
        index = int(angle / 45)

        return self.directions[index]

    def _relative_distance(self, origin_x: float, origin_y: float, target_x: float, target_y: float) -> float:
        # Calculate the relative distance from origin to target
        return math.sqrt((target_x - origin_x) ** 2 + (target_y - origin_y) ** 2)

    def _is_same_location(self, loc1: tuple[float, float], loc2: tuple[float, float]) -> bool:
        dx = abs(loc1[0] - loc2[0])
        dy = abs(loc1[1] - loc2[1])
        threshold = 30
        return dx <= threshold and dy <= threshold
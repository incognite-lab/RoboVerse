import pickle
import math
import os
import random
from time import time
from pathlib import Path
import torch
import torch.nn.functional as F
import threading

from metasim.utils.humanoid_robot_util import (
    neck_height_tensor,
    right_palm_position,
    right_palm_orientation,
    robot_position_tensor,
    door_angle_tensor,
)
from metasim.types import EnvState
from metasim.utils.chair_navigation import (
    CHAIR_FINAL_DISTANCE,
    CHAIR_FINAL_TOLERANCE,
    chair_back_direction_xy,
    forward_direction_xy,
)
from metasim.utils.chairman_grasp import STAGE2_FINGER_JOINT_TARGETS
try:
    from metasim.sim import BaseSimHandler
except:
    pass

STAGE_TIMEOUTS = {
    # Reference step counts at the original 50 Hz task-control rate.  The
    # checker converts them to the active dt below, so changing simulation
    # decimation no longer halves/doubles the physical time available.
    0: 800,  # Dojít k židli (16 s)
    1: 400,  # Reach + orientace + ustálení obou rukou (8 s)
    2: 300,  # Dosažení cílové polohy/orientace rukou a prstů (8 s)
    3: 800,  # Zatažení za židli
    4: 200,  # Otevření prstů při stabilním postoji (4 s)
    5: 200   # Svěšení rukou (4 s)
}
STAGE_TIMEOUT_REFERENCE_DT = 0.02
VELOCITY_THRESHOLD = 0.2
HEIGHT_THRESHOLD = 0.4
FACING_CHAIR_THRESHOLD = 0.90

HAND_VELOCITY_THRESHOLD = 0.30

# The target links are reference points near the palms, not tiny physical
# sockets. Five centimetres defines the stage-1 goal; stages 2/3 have a wider
# recovery envelope to allow whole-body sway while grasping and pulling.
DISTANCE_TO_CHAIR_HANDLE_THRESHOLD = 0.05
ORIENTATION_DISTANCE_HANDLE_THRESHOLD = 0.03
GRASP_DRIFT_THRESHOLD = 0.2
GRASP_FORCE_THRESHOLD = 0.5
GRASP_MIN_TIPS_PER_HAND = 2
STAGE2_FINGER_JOINT_TOLERANCE = 0.10
STAGE0_HOLD_STEPS = 10
STAGE1_HOLD_STEPS = 3
STAGE2_HOLD_STEPS = 4
STAGE3_HOLD_STEPS = 10
STAGE4_HOLD_STEPS = 3
STAGE5_HOLD_STEPS = 5

POS_THRESHOLD = 0.4
ORI_DOT_PRODUCT_THRESHOLD = 0.9
CHAIR_PULL_DISTANCE_THRESHOLD = 0.8

ARM_RESTING_THRESHOLD = 0.35
STAGE0_ROBOT_X_RANGE = (-4.0, -2.0)
STAGE0_ROBOT_Y_RANGE = (-1.2, 1.2)
STAGE0_CHAIR_X_RANGE = (0.5, 1.0)
STAGE0_CHAIR_Y_RANGE = (-0.2, 0.2)
STAGE0_CHAIR_ROT_RANGE = (1.27, 1.87)


def chairman_random_generator(handler: BaseSimHandler) -> torch.Generator:
    """Return the task RNG, isolated from policy initialization/training RNG."""
    seed = int(getattr(handler.task, "randomization_seed", 0))
    device = torch.device(handler.device)
    key = (str(device), seed)
    cached = getattr(handler, "_chairman_random_generator", None)
    if cached is None or cached[0] != key:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        cached = (key, generator)
        handler._chairman_random_generator = cached
    return cached[1]

def _held_condition(handler, name, idx, condition, required_steps):
    """Require a checker condition for consecutive control steps."""
    num_envs = handler.num_envs if hasattr(handler, "num_envs") else handler.env.num_envs
    counters = getattr(handler.task, name, None)
    if counters is None or counters.shape[0] != num_envs:
        counters = torch.zeros(num_envs, dtype=torch.long, device=idx.device)
        setattr(handler.task, name, counters)
    counters[idx] = torch.where(condition, counters[idx] + 1, torch.zeros_like(counters[idx]))
    return counters[idx] >= required_steps


def _held_seconds(handler, name, idx, condition, seconds):
    """Debounce recoverable events in physical time, not simulator steps."""
    dt = (getattr(handler.scenario.sim_params, "dt", None) or 0.002) * handler.scenario.decimation
    held = _held_condition(handler, name, idx, condition, max(1, int(math.ceil(seconds / dt))))
    return _failure(handler, name.removesuffix("_steps"), idx, held) if "failure" in name else held


def _failure(handler, name, idx, condition):
    masks = getattr(handler.task, "failure_masks", None)
    if masks is not None:
        if name not in masks:
            masks[name] = torch.zeros(handler.num_envs, dtype=torch.bool, device=idx.device)
        masks[name][idx] |= condition
    return condition


def _curriculum_limit(handler, available):
    cap = getattr(handler.task, "curriculum_max_stage", None)
    target = getattr(handler.task, 'dagger_target_stage', None)
    for limit in (cap, target):
        if limit is not None:
            available = min(available, int(limit))
    return available


# =========================================================
# SNAPSHOT CONFIG
# =========================================================

# Pokud True, při startu se načtou snapshoty z disku do RAM bufferu.
ENABLE_DISK_SNAPSHOT_LOAD = True

# Pokud True, nové snapshoty se budou průběžně zapisovat i na disk.
ENABLE_DISK_SNAPSHOT_SAVE = True

SNAPSHOT_DIR = Path("config_run/snapshots_chair/")
MAX_SNAPSHOTS = 100
# Pokud True, všechny envy vždy startují od stage 0
# a snapshot curriculum se zcela ignoruje.
FORCE_START_FROM_STAGE0 = False
RAM_SNAPSHOT_BUFFER = {1: [], 2: [], 3: [], 4: [], 5: []}
BUFFER_INITIALIZED = False
SNAPSHOT_BUFFER_VERSION = 0
UNSAVED_COUNT = 0
SYNC_THRESHOLD = 30  # Každých 50 uložených snapshotů se jeden zapíše trvale na disk
LOCK = threading.Lock()

def init_ram_buffer():
    """Inicializuje RAM snapshot buffer. Volitelně načte snapshoty z disku."""
    global BUFFER_INITIALIZED, RAM_SNAPSHOT_BUFFER, SNAPSHOT_BUFFER_VERSION

    if BUFFER_INITIALIZED:
        return

    # Vždy začneme s čistým RAM bufferem
    RAM_SNAPSHOT_BUFFER = {1: [], 2: [], 3: [], 4: [], 5: []}

    if not ENABLE_DISK_SNAPSHOT_LOAD:
        BUFFER_INITIALIZED = True
        SNAPSHOT_BUFFER_VERSION += 1
        print("RAM Snapshot Buffer inicializován bez načítání z disku.")
        return

    print("Inicializuji RAM Snapshot Buffer z disku...")
    for stage in range(1, 6):
        stage_dir = SNAPSHOT_DIR / f"stage_{stage}"
        if stage_dir.exists():
            files = list(stage_dir.glob("*.pkl"))
            for f in files:
                try:
                    with open(f, "rb") as file:
                        data = pickle.load(file)
                        RAM_SNAPSHOT_BUFFER[stage].append(data)
                except Exception:
                    pass

    BUFFER_INITIALIZED = True
    SNAPSHOT_BUFFER_VERSION += 1
    counts = [len(RAM_SNAPSHOT_BUFFER[s]) for s in range(1, 6)]
    print(f"RAM Buffer načten. Počty snapshotů pro stages 1-5: {counts}")


def load_requested_stage_snapshots(stage: int) -> int:
    """Load an explicitly requested restart stage even with disk curriculum off.

    Ordinary training still follows ENABLE_DISK_SNAPSHOT_LOAD. An explicit
    eval_start_stage/train_stage needs only its own saved restart states.
    """
    global SNAPSHOT_BUFFER_VERSION
    if RAM_SNAPSHOT_BUFFER[stage]:
        return len(RAM_SNAPSHOT_BUFFER[stage])
    stage_dir = SNAPSHOT_DIR / f"stage_{stage}"
    snapshots = []
    for path in sorted(stage_dir.glob("*.pkl")):
        try:
            with path.open("rb") as handle:
                snapshot = pickle.load(handle)
            if not isinstance(snapshot, dict) or not {"robots", "objects"} <= snapshot.keys():
                raise ValueError("expected robot and object state dictionaries")
            snapshots.append(snapshot)
            if len(snapshots) >= MAX_SNAPSHOTS:
                break
        except Exception as exc:
            print(f"Cannot load ChairMan snapshot {path}: {exc}")
    if snapshots:
        with LOCK:
            RAM_SNAPSHOT_BUFFER[stage].extend(snapshots)
            SNAPSHOT_BUFFER_VERSION += 1
        print(f"Loaded {len(snapshots)} restart snapshots for requested stage {stage} from {stage_dir}")
    return len(RAM_SNAPSHOT_BUFFER[stage])


def _sync_to_disk_worker(stage, snapshot_data, snapshot_idx):
    """Pracovník na pozadí, který uloží 1 soubor na disk bez zablokování tréninku."""
    if not ENABLE_DISK_SNAPSHOT_SAVE:
        return

    stage_dir = SNAPSHOT_DIR / f"stage_{stage}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    filename = stage_dir / f"snapshot_{snapshot_idx}.pkl"
    try:
        with open(filename, "wb") as f:
            pickle.dump(snapshot_data, f)
    except Exception:
        pass


# ---------------------------------------------------------
# VEKTORIZOVANÉ POMOCNÉ FUNKCE (S PŘED-MASKOVÁNÍM)
# ---------------------------------------------------------

def check_movement_chair(states: list[EnvState], handler: BaseSimHandler, idx: torch.Tensor) -> torch.BoolTensor:
    """Kontroluje pohyb židle POUZE pro aktivní indexy (idx)."""
    idx_base_chair = states.objects["chair"].body_names.index("base_link")
    chair_pos = states.objects["chair"].body_state[idx, idx_base_chair, :3]
    chair_ori = states.objects["chair"].body_state[idx, idx_base_chair, 3:7]

    initial_chair_ori = torch.tensor([7.0739e-01, 8.4260e-08, 0.0000e+00, 7.0683e-01], device=chair_ori.device)
    initial_chair_pos = torch.tensor([0.75, 0.0, 0.1], device=chair_pos.device)

    pos_diff = torch.norm(chair_pos - initial_chair_pos, dim=-1)
    dot_product = torch.abs(torch.sum(chair_ori * initial_chair_ori, dim=-1))

    return _failure(handler, "chair_displacement", idx, pos_diff > POS_THRESHOLD)

def common_chairman_checker(states: list[EnvState], handler: BaseSimHandler, idx: torch.Tensor, stage_id: int) -> torch.BoolTensor:
    """Kontroluje pád robota a nově i časový limit (timeout) pro danou stage."""
    num_envs = states.robots[handler.robot.name].joint_pos.shape[0]
    device = idx.device

    # Inicializace paměti pro kroky (proběhne jen při prvním průchodu)
    if not hasattr(handler.task, "stage_steps"):
        handler.task.stage_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        # -1 znamená, že prostředí ještě nemá zapsanou žádnou stage
        handler.task.recorded_stage = torch.full((num_envs,), -1, dtype=torch.long, device=device)

    # Zjistíme, jestli některé prostředí nepřešlo do nové stage od posledního kroku
    changed_mask = handler.task.recorded_stage[idx] != stage_id

    # Pokud ano, VYNULUJEME mu počítadlo času (dostává nový čas na novou stage)
    reset_idx = idx[changed_mask]
    if len(reset_idx) > 0:
        handler.task.stage_steps[reset_idx] = 0

    # Zapíšeme si aktuální stage
    handler.task.recorded_stage[idx] = stage_id

    # Inkrementujeme odpracovaný krok (o 1)
    handler.task.stage_steps[idx] += 1

    # --- 1. PODMÍNKA PÁDU ---
    is_fallen = neck_height_tensor(states, handler.robot.name)[idx] < HEIGHT_THRESHOLD

    # --- 2. PODMÍNKA TIMEOUTU ---
    reference_steps = STAGE_TIMEOUTS.get(stage_id, 9999)
    physics_dt = getattr(handler.scenario.sim_params, "dt", None) or 0.002
    task_dt = float(physics_dt) * int(handler.scenario.decimation)
    limit = max(
        1,
        int(round(reference_steps * STAGE_TIMEOUT_REFERENCE_DT / task_dt)),
    )
    is_timeout = handler.task.stage_steps[idx] > limit

    # Výsledek: Epizoda skončí, pokud robot spadne NEBO pokud mu vyprší čas
    return _failure(handler, "fall", idx, is_fallen) | _failure(handler, "stage_timeout", idx, is_timeout)

def get_batch_grasp_status(states: list[EnvState], handler: BaseSimHandler, force_threshold: float, idx: torch.Tensor) -> torch.Tensor:
    """Kontrola kontaktů POUZE pro indexy robotů ve Stage 2."""
    device = handler.device
    num_active = len(idx)

    contact_data = states.robots[handler.robot.name].contact
    if contact_data is None:
        return torch.zeros(num_active, dtype=torch.bool, device=device)

    # Vytažení POUZE aktivních řádků
    link_a = contact_data['link_a'][idx]
    link_b = contact_data['link_b'][idx]
    valid_mask = contact_data['valid_mask'][idx]

    forces = contact_data.get('force_b', contact_data.get('force', None))
    if forces is None:
        forces = torch.zeros((*link_a.shape, 3), device=device)
    else:
        forces = forces[idx]

    force_mags = torch.norm(forces, dim=-1)

    finger_tips = {"thumb_2": 0, "index_1": 1, "middle_1": 2}
    total_tips_per_hand = len(finger_tips)

    global_map = states.extras.get("global_link_map", {})
    num_bodies = states.extras.get("num_bodies_per_env", 1000)

    idx_to_tip_left = torch.full((num_bodies,), -1, dtype=torch.long, device=device)
    idx_to_tip_right = torch.full((num_bodies,), -1, dtype=torch.long, device=device)
    chair_ids = []

    for c_idx, (o_name, l_name) in global_map.items():
        if o_name == handler.robot.name:
            if "left" in l_name:
                for tip, t_id in finger_tips.items():
                    if tip in l_name: idx_to_tip_left[c_idx] = t_id
            elif "right" in l_name:
                for tip, t_id in finger_tips.items():
                    if tip in l_name: idx_to_tip_right[c_idx] = t_id
        elif o_name == "chair":
            chair_ids.append(c_idx)

    chair_ids = torch.tensor(chair_ids, device=device)

    base_a = link_a % num_bodies
    base_b = link_b % num_bodies

    a_is_chair = torch.isin(base_a, chair_ids)
    b_is_chair = torch.isin(base_b, chair_ids)

    contact_base = torch.where(b_is_chair, base_a, torch.where(a_is_chair, base_b, torch.tensor(-1, device=device)))
    valid_strong = valid_mask & (force_mags >= force_threshold) & (contact_base >= 0)

    left_status = torch.zeros((num_active, total_tips_per_hand), dtype=torch.bool, device=device)
    right_status = torch.zeros((num_active, total_tips_per_hand), dtype=torch.bool, device=device)

    for t_id in range(total_tips_per_hand):
        is_left_tip = (idx_to_tip_left[contact_base] == t_id)
        left_status[:, t_id] = torch.any(valid_strong & is_left_tip, dim=1)
        is_right_tip = (idx_to_tip_right[contact_base] == t_id)
        right_status[:, t_id] = torch.any(valid_strong & is_right_tip, dim=1)

    # Requiring all six tips at exactly the same instant made the transition
    # dominated by contact jitter. Two contacts per hand still constitutes a
    # real bilateral grasp and is robust to one unloaded fingertip.
    success_left = torch.sum(left_status, dim=1) >= GRASP_MIN_TIPS_PER_HAND
    success_right = torch.sum(right_status, dim=1) >= GRASP_MIN_TIPS_PER_HAND
    return success_left & success_right

def get_batch_any_grasp_status(states: list[EnvState], handler: BaseSimHandler, force_threshold: float, idx: torch.Tensor) -> torch.Tensor:
    """Kontrola kontaktů (Stage 3+) - Stačí, když se židle drží alespoň JEDNÍM prstem na každé ruce."""
    device = handler.device
    num_active = len(idx)

    contact_data = states.robots[handler.robot.name].contact
    if contact_data is None:
        return torch.zeros(num_active, dtype=torch.bool, device=device)

    link_a = contact_data['link_a'][idx]
    link_b = contact_data['link_b'][idx]
    valid_mask = contact_data['valid_mask'][idx]

    forces = contact_data.get('force_b', contact_data.get('force', None))
    if forces is None:
        forces = torch.zeros((*link_a.shape, 3), device=device)
    else:
        forces = forces[idx]

    force_mags = torch.norm(forces, dim=-1)

    finger_tips = {"thumb_2": 0, "index_1": 1, "middle_1": 2}
    total_tips_per_hand = len(finger_tips)

    global_map = states.extras.get("global_link_map", {})
    num_bodies = states.extras.get("num_bodies_per_env", 1000)

    idx_to_tip_left = torch.full((num_bodies,), -1, dtype=torch.long, device=device)
    idx_to_tip_right = torch.full((num_bodies,), -1, dtype=torch.long, device=device)
    chair_ids = []

    for c_idx, (o_name, l_name) in global_map.items():
        if o_name == handler.robot.name:
            if "left" in l_name:
                for tip, t_id in finger_tips.items():
                    if tip in l_name: idx_to_tip_left[c_idx] = t_id
            elif "right" in l_name:
                for tip, t_id in finger_tips.items():
                    if tip in l_name: idx_to_tip_right[c_idx] = t_id
        elif o_name == "chair":
            chair_ids.append(c_idx)

    chair_ids = torch.tensor(chair_ids, device=device)

    base_a = link_a % num_bodies
    base_b = link_b % num_bodies

    a_is_chair = torch.isin(base_a, chair_ids)
    b_is_chair = torch.isin(base_b, chair_ids)

    contact_base = torch.where(b_is_chair, base_a, torch.where(a_is_chair, base_b, torch.tensor(-1, device=device)))
    valid_strong = valid_mask & (force_mags >= force_threshold) & (contact_base >= 0)

    left_status = torch.zeros((num_active, total_tips_per_hand), dtype=torch.bool, device=device)
    right_status = torch.zeros((num_active, total_tips_per_hand), dtype=torch.bool, device=device)

    for t_id in range(total_tips_per_hand):
        is_left_tip = (idx_to_tip_left[contact_base] == t_id)
        left_status[:, t_id] = torch.any(valid_strong & is_left_tip, dim=1)
        is_right_tip = (idx_to_tip_right[contact_base] == t_id)
        right_status[:, t_id] = torch.any(valid_strong & is_right_tip, dim=1)

    # ZMĚNA ZDE: any() místo all() - stačí jeden prst (True) v daném sloupci
    success_left = torch.any(left_status, dim=1)
    success_right = torch.any(right_status, dim=1)

    return success_left & success_right
# ---------------------------------------------------------
# VEKTORIZOVANÉ CHECKERY S PŘED-MASKOVÁNÍM
# ---------------------------------------------------------

def stege0_chacker(states: list[EnvState], handler: BaseSimHandler, mask: torch.BoolTensor) -> tuple[torch.BoolTensor, torch.BoolTensor]:
    num_envs = mask.shape[0]
    terminated = torch.zeros(num_envs, dtype=torch.bool, device=mask.device)
    success = torch.zeros(num_envs, dtype=torch.bool, device=mask.device)

    # Získáme pouze indexy, kde je maska True (Optimalizace rychlosti GPU)
    idx = mask.nonzero(as_tuple=True)[0]
    if idx.numel() == 0:
        return terminated, success

    term_common = common_chairman_checker(states, handler, idx, stage_id=0) | check_movement_chair(states, handler, idx)
    # Stejný finální bod jako ve Stage0ReferenceVelocityReward: 0.77 m za
    # opěradlem, nezávisle na natočení židle ve světě.
    robot_state = states.robots[handler.robot.name]
    base_link_idx = robot_state.body_names.index("pelvis")
    robot_base_state = robot_state.body_state[idx, base_link_idx]
    robot_pos = robot_base_state[:, :3]
    robot_quat = robot_base_state[:, 3:7]
    chair_base_idx = states.objects["chair"].body_names.index("base_link")
    chair_state = states.objects["chair"].body_state[idx, chair_base_idx]
    chair_pos = chair_state[:, :3]
    chair_back_dir = chair_back_direction_xy(chair_state[:, 3:7])
    final_target = chair_pos[:, :2] + CHAIR_FINAL_DISTANCE * chair_back_dir
    final_position_error = torch.norm(robot_pos[:, :2] - final_target, dim=-1)

    to_chair = chair_pos[:, :2] - robot_pos[:, :2]
    to_chair = to_chair / torch.clamp(torch.norm(to_chair, dim=-1, keepdim=True), min=1.0e-6)
    robot_forward = forward_direction_xy(robot_quat)
    facing_chair = torch.sum(robot_forward * to_chair, dim=-1)

    # --- NOVÉ: Výpočet rychlosti robota ---
    # root_state obsahuje: pos(0:3), quat(3:7), lin_vel(7:10), ang_vel(10:13)
    robot_lin_vel_xy = robot_base_state[:, 7:9]
    # Úspěch chůze posuzujeme v rovině podlahy. Vertikální kmit pánve při
    # balancování není pohyb směrem od cíle a nemá blokovat přechod do stage 1.
    vel_norm = torch.norm(robot_lin_vel_xy, dim=-1)

    # Úspěch: robot je u finálního bodu, stojí a je čelem k židli.
    success_now = (
        (final_position_error <= CHAIR_FINAL_TOLERANCE)
        & (vel_norm < VELOCITY_THRESHOLD)
        & (facing_chair >= FACING_CHAIR_THRESHOLD)
    )
    success_cond = _held_condition(
        handler, "stage0_success_steps", idx, success_now, STAGE0_HOLD_STEPS
    )
    # Zápis výsledků zpět na správné indexy do velkého tenzoru
    terminated[idx] = term_common | success_cond
    success[idx] = success_cond & (~term_common)

    return terminated, success

def stege1_chacker(states: list[EnvState], handler: BaseSimHandler, mask: torch.BoolTensor) -> tuple[torch.BoolTensor, torch.BoolTensor]:
    num_envs = mask.shape[0]
    terminated = torch.zeros(num_envs, dtype=torch.bool, device=mask.device)
    success = torch.zeros(num_envs, dtype=torch.bool, device=mask.device)

    idx = mask.nonzero(as_tuple=True)[0]
    if idx.numel() == 0:
        return terminated, success

    term_common = common_chairman_checker(states, handler, idx, stage_id=1) | check_movement_chair(states, handler, idx)

    # --- POZICE A ORIENTACE RUKOU ---
    right_ee_pos = right_palm_position(states, handler.robot.name, ee_name="endeffector")[idx]
    right_ee_ori = right_palm_orientation(states, handler.robot.name, ee_name="endeffector")[idx]
    left_ee_pos = right_palm_position(states, handler.robot.name, ee_name="left_endeffector")[idx]
    left_ee_ori = right_palm_orientation(states, handler.robot.name, ee_name="left_endeffector")[idx]

    # --- NOVÉ: ZÍSKÁNÍ RYCHLOSTI RUKOU ---
    robot_state = states.robots[handler.robot.name]
    l_ee_idx = robot_state.body_names.index("left_endeffector")
    r_ee_idx = robot_state.body_names.index("endeffector")

    # Indexy 7:10 v body_state obsahují lineární rychlost [x, y, z]
    left_ee_vel = robot_state.body_state[idx, l_ee_idx, 7:10]
    right_ee_vel = robot_state.body_state[idx, r_ee_idx, 7:10]

    # Vypočítáme velikost rychlosti v m/s
    left_vel_norm = torch.norm(left_ee_vel, dim=-1)
    right_vel_norm = torch.norm(right_ee_vel, dim=-1)
    # -------------------------------------

    chair = states.objects["chair"]
    r_idx = chair.body_names.index("target_hand_right")
    l_idx = chair.body_names.index("target_hand_left")

    r_handle_pos, r_handle_ori = chair.body_state[idx, r_idx, :3], chair.body_state[idx, r_idx, 3:7]
    l_handle_pos, l_handle_ori = chair.body_state[idx, l_idx, :3], chair.body_state[idx, l_idx, 3:7]

    left_dist = torch.norm(left_ee_pos - l_handle_pos, dim=-1)
    right_dist = torch.norm(right_ee_pos - r_handle_pos, dim=-1)

    left_dot = torch.abs(torch.sum(l_handle_ori * left_ee_ori, dim=-1))
    right_dot = torch.abs(torch.sum(r_handle_ori * right_ee_ori, dim=-1))

    l_ori_dist = 1.0 - left_dot
    r_ori_dist = 1.0 - right_dot

    # Předpokládáme, že máte nadefinováno HAND_VELOCITY_THRESHOLD (např. 0.1 nebo 0.05)
    # Můžete zde použít i váš stávající VELOCITY_THRESHOLD


    # --- PŘIDÁNA PODMÍNKA RYCHLOSTI ---
    success_now = (left_dist < DISTANCE_TO_CHAIR_HANDLE_THRESHOLD) & \
                   (right_dist < DISTANCE_TO_CHAIR_HANDLE_THRESHOLD) & \
                   (l_ori_dist < ORIENTATION_DISTANCE_HANDLE_THRESHOLD) & \
                   (r_ori_dist < ORIENTATION_DISTANCE_HANDLE_THRESHOLD) & \
                   (left_vel_norm < HAND_VELOCITY_THRESHOLD) & \
                   (right_vel_norm < HAND_VELOCITY_THRESHOLD)
    success_cond = _held_condition(
        handler, "stage1_success_steps", idx, success_now, STAGE1_HOLD_STEPS
    )

    terminated[idx] = term_common | success_cond
    success[idx] = success_cond & (~term_common)
    return terminated, success


def stage2_grasp_pose_status(
    states: list[EnvState], robot_name: str, idx: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Evaluate the position, orientation and finger-pose stage-2 goals."""
    robot = states.robots[robot_name]
    chair = states.objects["chair"]

    right_ee_pos = right_palm_position(
        states, robot_name, ee_name="endeffector"
    )[idx]
    left_ee_pos = right_palm_position(
        states, robot_name, ee_name="left_endeffector"
    )[idx]
    right_ee_ori = F.normalize(
        right_palm_orientation(states, robot_name, ee_name="endeffector")[idx],
        dim=-1,
    )
    left_ee_ori = F.normalize(
        right_palm_orientation(
            states, robot_name, ee_name="left_endeffector"
        )[idx],
        dim=-1,
    )

    right_target = chair.body_state[
        idx, chair.body_names.index("target_hand_right")
    ]
    left_target = chair.body_state[
        idx, chair.body_names.index("target_hand_left")
    ]
    right_target_ori = F.normalize(right_target[:, 3:7], dim=-1)
    left_target_ori = F.normalize(left_target[:, 3:7], dim=-1)

    right_distance = torch.linalg.vector_norm(
        right_ee_pos - right_target[:, :3], dim=-1
    )
    left_distance = torch.linalg.vector_norm(
        left_ee_pos - left_target[:, :3], dim=-1
    )
    hands_near = (
        (right_distance <= DISTANCE_TO_CHAIR_HANDLE_THRESHOLD)
        & (left_distance <= DISTANCE_TO_CHAIR_HANDLE_THRESHOLD)
    )
    hands_in_recovery_envelope = (
        (right_distance <= GRASP_DRIFT_THRESHOLD)
        & (left_distance <= GRASP_DRIFT_THRESHOLD)
    )

    right_orientation_error = 1.0 - torch.abs(
        torch.sum(right_target_ori * right_ee_ori, dim=-1)
    )
    left_orientation_error = 1.0 - torch.abs(
        torch.sum(left_target_ori * left_ee_ori, dim=-1)
    )
    orientations_correct = (
        (right_orientation_error <= ORIENTATION_DISTANCE_HANDLE_THRESHOLD)
        & (left_orientation_error <= ORIENTATION_DISTANCE_HANDLE_THRESHOLD)
    )

    joint_names = list(robot.joint_names)
    missing = [
        name for name in STAGE2_FINGER_JOINT_TARGETS if name not in joint_names
    ]
    if missing:
        raise ValueError(f"Stage 2 checker is missing finger joints: {missing}")
    ordered_names = list(STAGE2_FINGER_JOINT_TARGETS)
    finger_indices = torch.tensor(
        [joint_names.index(name) for name in ordered_names],
        dtype=torch.long,
        device=robot.joint_pos.device,
    )
    finger_targets = torch.tensor(
        [STAGE2_FINGER_JOINT_TARGETS[name] for name in ordered_names],
        dtype=robot.joint_pos.dtype,
        device=robot.joint_pos.device,
    ).unsqueeze(0)
    finger_error = torch.abs(
        robot.joint_pos.index_select(1, finger_indices)[idx] - finger_targets
    )
    fingers_correct = torch.all(
        finger_error <= STAGE2_FINGER_JOINT_TOLERANCE, dim=-1
    )

    return {
        "hands_near": hands_near,
        "hands_in_recovery_envelope": hands_in_recovery_envelope,
        "orientations_correct": orientations_correct,
        "fingers_correct": fingers_correct,
    }


def stege2_chacker(states: list[EnvState], handler: BaseSimHandler, mask: torch.BoolTensor) -> tuple[torch.BoolTensor, torch.BoolTensor]:
    num_envs = mask.shape[0]
    terminated = torch.zeros(num_envs, dtype=torch.bool, device=mask.device)
    success = torch.zeros(num_envs, dtype=torch.bool, device=mask.device)

    idx = mask.nonzero(as_tuple=True)[0]
    if idx.numel() == 0:
        return terminated, success

    term_common = common_chairman_checker(states, handler, idx, stage_id=2) | check_movement_chair(states, handler, idx)

    pose_status = stage2_grasp_pose_status(states, handler.robot.name, idx)
    success_now = (
        pose_status["hands_near"]
        & pose_status["orientations_correct"]
        & pose_status["fingers_correct"]
    )
    success_cond = _held_condition(
        handler, "stage2_success_steps", idx, success_now, STAGE2_HOLD_STEPS
    )

    # Briefly leaving the grasp envelope is recoverable and therefore must not
    # reset the episode immediately. The reach/stillness rewards guide it back.
    drift_failure = _held_seconds(
        handler,
        "stage2_drift_failure_steps",
        idx,
        ~pose_status["hands_in_recovery_envelope"],
        0.15,
    )
    terminated[idx] = term_common | success_cond | drift_failure
    success[idx] = success_cond & (~term_common)
    return terminated, success

def stege3_chacker(states: list[EnvState], handler: BaseSimHandler, mask: torch.BoolTensor) -> tuple[torch.BoolTensor, torch.BoolTensor]:
    num_envs = mask.shape[0]
    terminated = torch.zeros(num_envs, dtype=torch.bool, device=mask.device)
    success = torch.zeros(num_envs, dtype=torch.bool, device=mask.device)

    idx = mask.nonzero(as_tuple=True)[0]
    if idx.numel() == 0:
        return terminated, success

    # --- 1. Spadl robot, nebo vypršel čas? ---
    # Po Stage 2 už je pohyb židle žádoucí, proto zde nepoužíváme check_movement_chair.
    term_common = common_chairman_checker(states, handler, idx, stage_id=3)

    # --- 2. Stejna kontrola uchopu jako ve Stage 2 ---
    # Fyzicky kontakt se zidli uz neni soucasti checkeru. Uchop je definovan
    # polohou a orientaci obou end-effektoru a cilovou polohou vsech prstu.
    pose_status = stage2_grasp_pose_status(states, handler.robot.name, idx)
    grasp_pose_correct = (
        pose_status["hands_near"]
        & pose_status["orientations_correct"]
        & pose_status["fingers_correct"]
    )
    drift_fail = ~pose_status["hands_in_recovery_envelope"]

    chair = states.objects["chair"]

    # --- 3. Kontrola posunu židle dozadu ---
    chair_base_idx = chair.body_names.index("base_link")
    chair_pos = chair.body_state[idx, chair_base_idx, :3]
    initial_chair_pos = torch.tensor([0.75, 0.0, 0.1], device=chair_pos.device)
    target_chair_pos = torch.tensor([-0.20, 0.0, 0.1], device=chair_pos.device)

    # Úspěch má odpovídat pozici, kterou vyžadují Stage 4/5.
    pulled_x = initial_chair_pos[0] - chair_pos[:, 0]
    chair_pos_diff = torch.norm(chair_pos - target_chair_pos, dim=-1)
    chair_moved_enough = (pulled_x >= CHAIR_PULL_DISTANCE_THRESHOLD) & (chair_pos_diff <= POS_THRESHOLD)

    # --- 4. Kontrola zastavení robota i židle ---
    base_link_idx = states.robots[handler.robot.name].body_names.index("pelvis")
    robot_lin_vel = states.robots[handler.robot.name].body_state[idx, base_link_idx, 7:10]
    vel_norm = torch.norm(robot_lin_vel[:, :2], dim=-1)
    standing_still = vel_norm < VELOCITY_THRESHOLD
    chair_lin_vel = chair.body_state[idx, chair_base_idx, 7:10]
    chair_standing_still = torch.norm(chair_lin_vel, dim=-1) < VELOCITY_THRESHOLD

    # --- VYHODNOCENÍ ---
    # Stejne jako ve Stage 2 je kratke opusteni presne cilove pozice
    # opravitelne. Reset nastane pouze pri padu/timeoutu nebo kdyz ruce zustanou
    # mimo siroky recovery envelope. Chybejici kontakt uz reset nezpusobuje.
    fail_cond = term_common | _held_seconds(
        handler, "stage3_drift_failure_steps", idx, drift_fail, 0.15
    )

    # Success requires a short stable hold. Without checking the chair speed,
    # stage 4 could start while the chair was still rolling and fail before its
    # policy had a chance to act.
    success_now = (
        (~fail_cond)
        & (~drift_fail)
        & grasp_pose_correct
        & chair_moved_enough
        & standing_still
        & chair_standing_still
    )
    success_cond = _held_condition(
        handler, "stage3_success_steps", idx, success_now, STAGE3_HOLD_STEPS
    )

    # Pokud selže, tak skončil epizodu. Pokud uspěje, taky ukončí checker, ale se sukcessem.
    terminated[idx] = fail_cond | success_cond
    success[idx] = success_cond

    return terminated, success
def stege4_chacker(states: list[EnvState], handler: BaseSimHandler, mask: torch.BoolTensor) -> tuple[torch.BoolTensor, torch.BoolTensor]:
    num_envs = mask.shape[0]
    terminated = torch.zeros(num_envs, dtype=torch.bool, device=mask.device)
    success = torch.zeros(num_envs, dtype=torch.bool, device=mask.device)

    idx = mask.nonzero(as_tuple=True)[0]
    if idx.numel() == 0: return terminated, success

    # --- 1. Kontrola pádu robota ---
    # Židle už má být odtažená; její stabilitu kontrolujeme níže vůči nové cílové pozici.
    term_common = common_chairman_checker(states, handler, idx, stage_id=4)

    # --- 2. Kontrola pohybu ŽIDLE (Nesmí se pohnout z NOVÉ pozice) ---
    chair_base_idx = states.objects["chair"].body_names.index("base_link")
    chair_pos = states.objects["chair"].body_state[idx, chair_base_idx, :3]
    chair_lin_vel = states.objects["chair"].body_state[idx, chair_base_idx, 7:10]

    # Cílová pozice ze Stage 3 (0.75 - 1.0 = -0.25)
    target_chair_pos = torch.tensor([-0.20, 0.0, 0.1], device=mask.device)
    chair_pos_diff = torch.norm(chair_pos - target_chair_pos, dim=-1)
    chair_vel_norm = torch.norm(chair_lin_vel, dim=-1)

    # Termination: Pokud židle ujela pryč z cíle, nebo do ní drbnul a získala rychlost
    chair_moved = (chair_pos_diff > POS_THRESHOLD) | (chair_vel_norm > VELOCITY_THRESHOLD)

    # --- 3. Kontrola pohybu ROBOTA (Nesmí se hýbat) ---
    base_link_idx = states.robots[handler.robot.name].body_names.index("pelvis")
    robot_lin_vel = states.robots[handler.robot.name].body_state[idx, base_link_idx, 7:10]
    robot_vel_norm = torch.norm(robot_lin_vel[:, :2], dim=-1)

    # Termination: Pokud robot neudrží stabilitu a začne padat/couvat
    robot_moved = robot_vel_norm > VELOCITY_THRESHOLD

    # --- 4. Ruce musi zustat na pohyblivych targetech zidle ---
    # Stage 4 uz nevyzaduje zavrenou polohu prstu, proto z pose statusu
    # pouzivame pouze pozici a orientaci end-effektoru.
    pose_status = stage2_grasp_pose_status(states, handler.robot.name, idx)
    hands_retained = (
        pose_status["hands_near"] & pose_status["orientations_correct"]
    )
    hand_drift = ~pose_status["hands_in_recovery_envelope"]

    # --- 5. Kontrola OTEVŘENÍ PRSTŮ ---
    # Automaticky najdeme indexy všech prstů
    joint_names = states.robots[handler.robot.name].joint_names
    finger_keywords = ["thumb", "index", "middle"]
    finger_indices = [i for i, name in enumerate(joint_names) if any(k in name for k in finger_keywords)]

    # Získáme pozice prstů a zkontrolujeme, zda jsou blízko 0.0 (otevřeno)
    q_fingers = states.robots[handler.robot.name].joint_pos[idx][:, finger_indices]

    # max() vrátí tuple (values, indices), chceme jen values na indexu [0]
    max_finger_angle = torch.max(torch.abs(q_fingers), dim=-1)[0]

    # Úspěch: Nejvíce ohnutý prst musí být pod naším thresholdem (0.15)
    FINGER_OPEN_THRESHOLD = 0.15
    fingers_open = max_finger_angle < FINGER_OPEN_THRESHOLD

    # --- VYHODNOCENÍ ---
    # FAIL: Pokud robot spadne, pohne zidli, sam se zacne pohybovat, nebo ruce
    # zustanou mimo siroky recovery envelope. Samotne otevreni prstu neni fail.
    motion_failure = _held_seconds(handler, "stage4_motion_failure_steps", idx,
                                   chair_moved | robot_moved, 0.20)
    hand_drift_failure = _held_seconds(
        handler, "stage4_hand_drift_failure_steps", idx, hand_drift, 0.15
    )
    fail_cond = (term_common
                 | _failure(handler, "chair_displacement", idx,
                            chair_pos_diff > POS_THRESHOLD)
                 | motion_failure | hand_drift_failure)
    success_cond = _held_seconds(handler, "stage4_success_steps", idx,
        (~fail_cond) & (~chair_moved) & (~robot_moved)
        & hands_retained & fingers_open, 0.10)

    # Ukončení a zápis výsledků
    terminated[idx] = fail_cond | success_cond
    success[idx] = success_cond

    return terminated, success

def stege5_chacker(states: list[EnvState], handler: BaseSimHandler, mask: torch.BoolTensor) -> tuple[torch.BoolTensor, torch.BoolTensor]:
    num_envs = mask.shape[0]
    terminated = torch.zeros(num_envs, dtype=torch.bool, device=mask.device)
    success = torch.zeros(num_envs, dtype=torch.bool, device=mask.device)

    idx = mask.nonzero(as_tuple=True)[0]
    if idx.numel() == 0:
        return terminated, success

    # --- 1. Kontrola pádu robota ---
    # Židle už má být odtažená; její stabilitu kontrolujeme níže vůči nové cílové pozici.
    term_common = common_chairman_checker(states, handler, idx, stage_id=5)

    # --- 2. Kontrola pohybu ŽIDLE (Nesmí se pohnout z NOVÉ pozice) ---
    # Židle už je odtažená na pozici x = -0.25
    chair_base_idx = states.objects["chair"].body_names.index("base_link")
    chair_pos = states.objects["chair"].body_state[idx, chair_base_idx, :3]
    chair_lin_vel = states.objects["chair"].body_state[idx, chair_base_idx, 7:10]

    target_chair_pos = torch.tensor([-0.25, 0.0, 0.1], device=mask.device)
    chair_pos_diff = torch.norm(chair_pos - target_chair_pos, dim=-1)
    chair_vel_norm = torch.norm(chair_lin_vel, dim=-1)

    # Termination: Židle odjela, nebo do ní kopnul a rozjela se
    chair_moved = (chair_pos_diff > POS_THRESHOLD) | (chair_vel_norm > VELOCITY_THRESHOLD)

    # --- 3. Kontrola pohybu ROBOTA (Nesmí couvat ani jít vpřed) ---
    base_link_idx = states.robots[handler.robot.name].body_names.index("pelvis")
    robot_lin_vel = states.robots[handler.robot.name].body_state[idx, base_link_idx, 7:10]
    robot_vel_norm = torch.norm(robot_lin_vel[:, :2], dim=-1)

    # Termination: Robot nezastavil, potácí se
    robot_moved = robot_vel_norm > VELOCITY_THRESHOLD

    # --- 4. Kontrola RUKOU PODÉL TĚLA (Success condition) ---
    # Zkontrolujeme klíčové klouby ramen a loktů, zda jsou blízko nuly
    joint_names = states.robots[handler.robot.name].joint_names
    arm_joints_to_check = [
        "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
        "left_shoulder_roll_joint", "right_shoulder_roll_joint",
        "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
        "left_elbow_joint", "right_elbow_joint"
    ]

    arm_indices = []
    for i, name in enumerate(joint_names):
        if name in arm_joints_to_check:
            arm_indices.append(i)

    q_arms = states.robots[handler.robot.name].joint_pos[idx][:, arm_indices]

    # max() vrátí nejdále vychýlený kloub ze všech osmi sledovaných
    max_arm_angle = torch.max(torch.abs(q_arms), dim=-1)[0]

    # Jsou ruce spuštěné volně podél těla?
    arms_are_down = max_arm_angle < ARM_RESTING_THRESHOLD

    # --- VYHODNOCENÍ ---
    # FAIL: Pokud robot spadne, posune odloženou židli, nebo nezvládne zastavit a padá do stran
    motion_failure = _held_seconds(handler, "stage5_motion_failure_steps", idx,
                                   chair_moved | robot_moved, 0.20)
    fail_cond = term_common | _failure(handler, "chair_displacement", idx, chair_pos_diff > POS_THRESHOLD) | motion_failure
    finger_ids = [i for i, name in enumerate(joint_names)
                  if any(part in name for part in ("thumb", "index", "middle"))]
    fingers_open = torch.max(torch.abs(
        states.robots[handler.robot.name].joint_pos[idx][:, finger_ids]), dim=-1).values < 0.15
    success_cond = _held_seconds(handler, "stage5_success_steps", idx,
        (~fail_cond) & (~chair_moved) & (~robot_moved) & arms_are_down & fingers_open, 0.10)

    # Ukončení a zápis výsledků
    terminated[idx] = fail_cond | success_cond
    success[idx] = success_cond

    return terminated, success

def _repeat_packed_state(packed, count: int):
    """Create a writable reset batch from a cached one-row GPU template."""
    return {
        obj_name: {
            key: value.expand((count,) + value.shape[1:]).clone()
            for key, value in entity.items()
        }
        for obj_name, entity in packed.items()
    }


def _randomize_stage0_batch(handler: BaseSimHandler, batch, generator=None) -> None:
    """Randomize every mobile-G1 stage-0 row directly in the packed batch."""
    if handler.robot.name != "g1_with_hands":
        return

    robot = batch[handler.robot.name]
    count = robot["pos"].shape[0]
    device = robot["pos"].device
    dtype = robot["pos"].dtype
    if generator is None:
        generator = chairman_random_generator(handler)

    robot_x = torch.empty(count, device=device, dtype=dtype).uniform_(
        *STAGE0_ROBOT_X_RANGE, generator=generator
    )
    robot_y = torch.empty(count, device=device, dtype=dtype).uniform_(
        *STAGE0_ROBOT_Y_RANGE, generator=generator
    )
    robot["pos"][:, 0] = robot_x
    robot["pos"][:, 1] = robot_y

    # A floating-base Genesis entity also stores its root pose at the start of
    # qpos. Keep both representations consistent because set_packed_state_batch
    # installs qpos when it is present.
    qpos = robot.get("qpos")
    if qpos is not None and qpos.shape[1] >= 7:
        qpos[:, 0] = robot_x
        qpos[:, 1] = robot_y

    chair = batch["chair"]
    chair_inst = handler.object_inst_dict["chair"]
    joint_names = [
        joint.name for joint in chair_inst.joints if joint.name != "root_joint"
    ]
    joint_indices = {name: index for index, name in enumerate(joint_names)}
    required = ("floor_slide_x", "floor_slide_y", "floor_rotate_z")
    missing = [name for name in required if name not in joint_indices]
    if missing:
        raise RuntimeError(f"Chair stage-0 randomization is missing joints: {missing}")

    values = {
        "floor_slide_x": torch.empty(count, device=device, dtype=dtype).uniform_(
            *STAGE0_CHAIR_X_RANGE, generator=generator
        ),
        "floor_slide_y": torch.empty(count, device=device, dtype=dtype).uniform_(
            *STAGE0_CHAIR_Y_RANGE, generator=generator
        ),
        "floor_rotate_z": torch.empty(count, device=device, dtype=dtype).uniform_(
            *STAGE0_CHAIR_ROT_RANGE, generator=generator
        ),
    }
    joint_pos = chair["joint_pos"]
    chair_qpos = chair.get("qpos")
    qpos_offset = (
        0
        if chair_qpos is None or chair_qpos.shape[1] == joint_pos.shape[1]
        else 7
    )
    for name, value in values.items():
        index = joint_indices[name]
        joint_pos[:, index] = value
        if chair_qpos is not None:
            chair_qpos[:, qpos_offset + index] = value


def _cached_stage0_batch(handler: BaseSimHandler, env_ids: torch.Tensor, generator=None):
    """Return a cached stage-0 template randomized independently per reset row."""
    cache_key = (handler.robot.name, str(handler.device))
    cache = getattr(handler, "_chairman_stage0_state_cache", None)
    if cache is None or cache[0] != cache_key:
        cache = (cache_key, handler.pack_state_batch([stage0_init(handler.robot.name)]))
        handler._chairman_stage0_state_cache = cache

    batch = _repeat_packed_state(cache[1], env_ids.numel())
    _randomize_stage0_batch(handler, batch, generator)
    randomizer = getattr(handler.task, "randomize_chairman_reset_batch", None)
    if callable(randomizer):
        # A future randomizer can modify root poses, qpos and qvel in place;
        # all tensors are already on the simulator device.
        randomizer(batch, env_ids=env_ids)
    return batch


def _snapshot_tensor_banks(handler: BaseSimHandler, max_stage: int):
    """Lazily convert loaded snapshot dictionaries to reusable GPU tensors."""
    cache = getattr(handler, "_chairman_snapshot_tensor_cache", None)
    if cache is not None and cache[0] == SNAPSHOT_BUFFER_VERSION:
        banks = cache[1]
        # Curriculum can unlock more stages without changing the reservoir.
        for stage in range(1, max_stage + 1):
            if stage not in banks and RAM_SNAPSHOT_BUFFER[stage]:
                banks[stage] = handler.pack_state_batch(RAM_SNAPSHOT_BUFFER[stage])
        return banks

    banks = {
        stage: handler.pack_state_batch(RAM_SNAPSHOT_BUFFER[stage])
        for stage in range(1, max_stage + 1)
        if RAM_SNAPSHOT_BUFFER[stage]
    }
    handler._chairman_snapshot_tensor_cache = (SNAPSHOT_BUFFER_VERSION, banks)
    return banks


def _copy_packed_rows(destination, source, row_ids, source_ids):
    """Scatter selected snapshot rows into a reset batch on the GPU."""
    for obj_name, destination_entity in destination.items():
        source_entity = source.get(obj_name)
        if source_entity is None:
            continue
        for key, destination_value in destination_entity.items():
            source_value = source_entity.get(key)
            if source_value is not None:
                destination_value[row_ids] = source_value.index_select(0, source_ids)


def chairman_evaluation_banks(handler, stages):
    """Capture packed restart states for fair teacher/student comparisons."""
    stages = tuple(stage for stage in stages if stage > 0)
    for stage in stages:
        load_requested_stage_snapshots(stage)
    banks = _snapshot_tensor_banks(handler, max(stages, default=0))
    return {stage: banks[stage] for stage in stages if stage in banks}


def _reset_chairman_legacy(
    handler: BaseSimHandler,
    env_ids: torch.Tensor,
    current_stages: torch.Tensor,
    completed_stages: torch.Tensor,
    reset_to_stage0: bool,
    requested_stage: int | None,
):
    """Compatibility path for simulators without the Genesis tensor API."""
    cpu_ids = env_ids.detach().cpu().tolist()
    stage0_state = stage0_init(handler.robot.name)
    states = [stage0_state] * handler.num_envs
    max_available_stage = 0
    if not reset_to_stage0:
        for stage in range(1, 6):
            if RAM_SNAPSHOT_BUFFER[stage]:
                max_available_stage = stage
            else:
                break

    selected_stages = []
    max_available_stage = _curriculum_limit(handler, max_available_stage)
    for env_id in cpu_ids:
        if requested_stage is not None:
            stage = requested_stage
        else:
            stage = 0 if reset_to_stage0 else random.randint(0, max_available_stage)
        state = load_snapshot_chairman(stage) if stage > 0 else None
        if state is None and stage > 0 and getattr(handler.task, "train_stage", None) is not None:
            raise RuntimeError(
                f"Cannot restore training snapshot for stage {stage}; "
                "check snapshot availability and FORCE_START_FROM_STAGE0."
            )
        if state is None:
            stage = 0
            state = stage0_state
        selected_stages.append(stage)
        states[env_id] = state

    selected_stages_tensor = torch.as_tensor(
        selected_stages, dtype=torch.long, device=handler.device
    )
    current_stages.index_copy_(0, env_ids, selected_stages_tensor)
    completed_stages.index_fill_(0, env_ids, 0)
    handler.set_states(states=states, env_ids=cpu_ids)
    return handler.get_states()


def reset_chairman(
    handler: BaseSimHandler,
    env_ids: list[int] | torch.Tensor | None = None,
):
    global BUFFER_INITIALIZED

    if not BUFFER_INITIALIZED:
        init_ram_buffer()

    if env_ids is None:
        env_ids = torch.arange(handler.num_envs, dtype=torch.long, device=handler.device)
    elif not isinstance(env_ids, torch.Tensor):
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=handler.device)
    else:
        env_ids = env_ids.to(device=handler.device, dtype=torch.long)
    env_ids = env_ids.flatten()
    reset_count = env_ids.numel()
    if reset_count == 0:
        return

    for counter_name in (
        "stage0_success_steps", "stage1_success_steps", "stage2_success_steps",
        "stage3_success_steps",
        "stage2_drift_failure_steps", "stage3_drift_failure_steps",
        "stage4_motion_failure_steps", "stage4_hand_drift_failure_steps",
        "stage5_motion_failure_steps", "stage4_success_steps", "stage5_success_steps",
    ):
        counter = getattr(handler.task, counter_name, None)
        if counter is not None:
            counter.index_fill_(0, env_ids, 0)

    reward_functions = handler.task.reward_functions
    current_stages = reward_functions[0].actual_stage
    if current_stages is None:
        current_stages = torch.zeros(handler.num_envs, dtype=torch.long, device=handler.device)
        completed_stages = torch.zeros_like(current_stages)
    else:
        completed_stages = reward_functions[0].completed_stages

    # Rewards share these tensors.  Only one indexed write is then needed per
    # reset instead of one small GPU operation per reward and environment.
    for reward_fn in reward_functions:
        reward_fn.actual_stage = current_stages
        reward_fn.completed_stages = completed_stages

    use_snapshot_curriculum = bool(getattr(handler.task, "use_snapshot_curriculum", True))
    requested_stage = getattr(handler.task, "eval_start_stage", None)
    training_stage = getattr(handler.task, "train_stage", None)
    if training_stage is not None:
        requested_stage = training_stage
    stage_option = "train_stage" if training_stage is not None else "eval_start_stage"
    if requested_stage is not None:
        if isinstance(requested_stage, bool) or not isinstance(requested_stage, int):
            raise ValueError(
                f"{stage_option} must be an integer from 0 to 5, got {requested_stage!r}"
            )
        if not 0 <= requested_stage <= 5:
            raise ValueError(
                f"{stage_option} must be between 0 and 5, got {requested_stage}"
            )
        target_stage = getattr(handler.task, 'dagger_target_stage', None)
        if target_stage is not None and requested_stage > target_stage:
            raise ValueError(f'{stage_option} exceeds dagger_target_stage={target_stage}')
        if requested_stage > 0:
            load_requested_stage_snapshots(requested_stage)
        if requested_stage > 0 and not RAM_SNAPSHOT_BUFFER[requested_stage]:
            stage_dir = SNAPSHOT_DIR / f"stage_{requested_stage}"
            raise RuntimeError(
                f"Cannot start from stage {requested_stage} ({stage_option}): no snapshot is available. "
                f"Expected snapshots in {stage_dir}."
            )

    reset_to_stage0 = (
        requested_stage == 0
        if requested_stage is not None
        else (
            FORCE_START_FROM_STAGE0
            or bool(getattr(handler.task, "reset_to_stage0", False))
            or not use_snapshot_curriculum
        )
    )

    if not hasattr(handler, "pack_state_batch") or not hasattr(handler, "set_packed_state_batch"):
        states = _reset_chairman_legacy(
            handler,
            env_ids,
            current_stages,
            completed_stages,
            reset_to_stage0,
            requested_stage,
        )
        if hasattr(handler.task, "recorded_stage"):
            handler.task.recorded_stage.index_fill_(0, env_ids, -1)
        for reward_fn in reward_functions:
            if hasattr(reward_fn, "reset"):
                reward_fn.reset(env_ids=env_ids, states=states)
        return

    evaluation = getattr(handler.task, "dagger_inline_evaluation", None)
    if evaluation is None:
        train_rows = None
        train_ids = env_ids
    else:
        starts = evaluation.starts[env_ids]
        train_rows = (starts < 0).nonzero(as_tuple=True)[0]
        train_ids = env_ids[train_rows]
    reset_batch = _cached_stage0_batch(handler, train_ids) if train_ids.numel() else None
    train_count = train_ids.numel()

    if reset_to_stage0:
        new_stages = torch.zeros(train_count, dtype=torch.long, device=handler.device)
    else:
        if requested_stage is not None:
            max_available_stage = requested_stage
        else:
            max_available_stage = 0
            for stage in range(1, 6):
                if RAM_SNAPSHOT_BUFFER[stage]:
                    max_available_stage = stage
                else:
                    break

        if requested_stage is None:
            max_available_stage = _curriculum_limit(handler, max_available_stage)
            new_stages = torch.randint(
                0,
                max_available_stage + 1,
                (train_count,),
                device=handler.device,
                generator=chairman_random_generator(handler),
            )
        else:
            new_stages = torch.full(
                (train_count,), requested_stage, dtype=torch.long, device=handler.device
            )
        snapshot_banks = _snapshot_tensor_banks(handler, max_available_stage) if train_count else {}
        for stage in range(1, max_available_stage + 1):
            row_ids = (new_stages == stage).nonzero(as_tuple=False).flatten()
            bank = snapshot_banks.get(stage)
            if row_ids.numel() == 0 or bank is None:
                continue
            first_entity = next(iter(bank.values()))
            bank_size = next(iter(first_entity.values())).shape[0]
            source_ids = torch.randint(
                0,
                bank_size,
                (row_ids.numel(),),
                device=handler.device,
                generator=chairman_random_generator(handler),
            )
            _copy_packed_rows(reset_batch, bank, row_ids, source_ids)

    if evaluation is not None:
        eval_rows = (starts >= 0).nonzero(as_tuple=True)[0]
        if eval_rows.numel():
            eval_ids = env_ids[eval_rows]
            eval_starts = starts[eval_rows]
            eval_batch = _cached_stage0_batch(handler, eval_ids, evaluation.generator)
            for stage in evaluation.active_stages:
                if stage == 0:
                    continue
                rows = (eval_starts == stage).nonzero(as_tuple=True)[0]
                if not rows.numel():
                    continue
                bank = evaluation.banks[stage]
                bank_size = next(iter(next(iter(bank.values())).values())).shape[0]
                sources = torch.randint(bank_size, (rows.numel(),), device=handler.device,
                                        generator=evaluation.generator)
                _copy_packed_rows(eval_batch, bank, rows, sources)
            if train_count:
                combined = {name: {key: value.new_empty((reset_count, *value.shape[1:]))
                                   for key, value in entity.items()} for name, entity in eval_batch.items()}
                _copy_packed_rows(combined, reset_batch, train_rows,
                                  torch.arange(train_count, device=handler.device))
                _copy_packed_rows(combined, eval_batch, eval_rows,
                                  torch.arange(eval_rows.numel(), device=handler.device))
                reset_batch = combined
                starts[train_rows] = new_stages
            else:
                reset_batch = eval_batch
            new_stages = starts

    current_stages.index_copy_(0, env_ids, new_stages)
    completed_stages.index_fill_(0, env_ids, 0)
    if hasattr(handler.task, "recorded_stage"):
        handler.task.recorded_stage.index_fill_(0, env_ids, -1)

    handler.set_packed_state_batch(reset_batch, env_ids=env_ids)
    states = handler.get_states()
    for reward_fn in reward_functions:
        if hasattr(reward_fn, "reset"):
            reward_fn.reset(env_ids=env_ids, states=states)



def _store_snapshot(stage: int, snapshot_data: dict) -> int:
    """Insert one already CPU-resident snapshot into the curriculum buffer."""
    global UNSAVED_COUNT, SNAPSHOT_BUFFER_VERSION
    with LOCK:
        if len(RAM_SNAPSHOT_BUFFER[stage]) < MAX_SNAPSHOTS:
            RAM_SNAPSHOT_BUFFER[stage].append(snapshot_data)
            idx = len(RAM_SNAPSHOT_BUFFER[stage]) - 1
        else:
            idx = random.randint(0, MAX_SNAPSHOTS - 1)
            RAM_SNAPSHOT_BUFFER[stage][idx] = snapshot_data

        SNAPSHOT_BUFFER_VERSION += 1
        UNSAVED_COUNT += 1
        trigger_sync = False
        if ENABLE_DISK_SNAPSHOT_SAVE and UNSAVED_COUNT >= SYNC_THRESHOLD:
            trigger_sync = True
            UNSAVED_COUNT = 0

    # Volitelný zápis na disk
    if trigger_sync:
        thread = threading.Thread(target=_sync_to_disk_worker, args=(stage, snapshot_data, idx))
        thread.start()
    return idx


def _update_snapshot_tensor_cache(handler, stage: int, index: int, snapshot_data: dict, old_version: int):
    """Incrementally mirror one CPU reservoir update into an existing GPU bank."""
    cache = getattr(handler, "_chairman_snapshot_tensor_cache", None)
    if cache is None or cache[0] != old_version:
        return

    banks = cache[1]
    bank = banks.get(stage)
    if bank is None:
        # A stage omitted by the curriculum may already have many CPU rows.
        # Do not create a one-row bank with a reservoir index larger than zero.
        banks[stage] = handler.pack_state_batch(RAM_SNAPSHOT_BUFFER[stage])
    else:
        packed_row = handler.pack_state_batch([snapshot_data])
        expected_size = len(RAM_SNAPSHOT_BUFFER[stage])
        sizes = {value.shape[0] for entity in bank.values() for value in entity.values()}
        append = sizes == {expected_size - 1} and index == expected_size - 1
        replace = sizes == {expected_size} and 0 <= index < expected_size
        same_fields = bank.keys() == packed_row.keys() and all(
            bank[name].keys() == entity.keys() for name, entity in packed_row.items()
        )
        if not same_fields or not (append or replace):
            banks[stage] = handler.pack_state_batch(RAM_SNAPSHOT_BUFFER[stage])
            handler._chairman_snapshot_tensor_cache = (SNAPSHOT_BUFFER_VERSION, banks)
            return
        for obj_name, row_entity in packed_row.items():
            if obj_name not in bank:
                bank[obj_name] = row_entity
                continue
            for key, row_value in row_entity.items():
                bank_value = bank[obj_name].get(key)
                if bank_value is None:
                    bank[obj_name][key] = row_value
                elif index == bank_value.shape[0]:
                    bank[obj_name][key] = torch.cat((bank_value, row_value), dim=0)
                else:
                    bank_value[index] = row_value[0]
    handler._chairman_snapshot_tensor_cache = (SNAPSHOT_BUFFER_VERSION, banks)


def save_snapshots_chairman(
    handler: BaseSimHandler,
    env_ids: torch.Tensor,
    stages: torch.Tensor,
) -> list[tuple[int, int]]:
    """Capture selected environments with one batched transfer per state field.

    Snapshot dictionaries intentionally live on CPU because resets and optional
    pickle persistence consume them there.  Batching avoids dozens of CUDA
    synchronizations for every successful environment.
    """
    if FORCE_START_FROM_STAGE0 or not bool(
        getattr(handler.task, "use_snapshot_curriculum", True)
    ):
        return []
    env_ids = env_ids.to(device=handler.device, dtype=torch.long).flatten()
    stages = stages.to(device=handler.device, dtype=torch.long).flatten()
    if env_ids.numel() == 0:
        return []
    env_ids_cpu = env_ids.detach().cpu().tolist()
    stages_cpu = stages.detach().cpu().tolist()
    full_states = handler.get_states()

    robot_name = handler.robot.name
    robot_state = full_states.robots[robot_name]
    robot_joint_names = robot_state.joint_names.tolist()
    robot_root = robot_state.root_state.index_select(0, env_ids).detach().cpu()
    robot_q = robot_state.joint_pos.index_select(0, env_ids).detach().cpu().numpy()
    robot_dq = robot_state.joint_vel.index_select(0, env_ids).detach().cpu().numpy()

    object_batches = {}
    for obj_name, obj_state in full_states.objects.items():
        object_batches[obj_name] = (
            obj_state.joint_names.tolist(),
            obj_state.root_state.index_select(0, env_ids).detach().cpu(),
            obj_state.joint_pos.index_select(0, env_ids).detach().cpu().numpy(),
            obj_state.joint_vel.index_select(0, env_ids).detach().cpu().numpy(),
        )

    saved = []
    for row, (env_id, stage) in enumerate(zip(env_ids_cpu, stages_cpu)):
        stage = int(stage)
        if stage not in RAM_SNAPSHOT_BUFFER:
            continue
        snapshot_data = {"robots": {}, "objects": {}}
        snapshot_data["robots"][robot_name] = {
            "pos": robot_root[row, :3].clone(),
            "rot": robot_root[row, 3:7].clone(),
            "dof_pos": dict(zip(robot_joint_names, robot_q[row])),
            "dof_vel": dict(zip(robot_joint_names, robot_dq[row])),
        }
        for obj_name, (joint_names, root, joint_pos, joint_vel) in object_batches.items():
            obj_data = {
                "pos": root[row, :3].clone(),
                "rot": root[row, 3:7].clone(),
                "dof_pos": dict(zip(joint_names, joint_pos[row])),
                "dof_vel": dict(zip(joint_names, joint_vel[row])),
            }
            snapshot_data["objects"][obj_name] = obj_data
        old_version = SNAPSHOT_BUFFER_VERSION
        snapshot_index = _store_snapshot(stage, snapshot_data)
        if hasattr(handler, "pack_state_batch"):
            _update_snapshot_tensor_cache(
                handler, stage, snapshot_index, snapshot_data, old_version
            )
        saved.append((int(env_id), stage))
    return saved


def save_snapshot_chairman(handler: BaseSimHandler, env_id: int, stage: int) -> None:
    """Backward-compatible single-environment snapshot API."""
    save_snapshots_chairman(
        handler,
        torch.tensor([env_id], dtype=torch.long, device=handler.device),
        torch.tensor([stage], dtype=torch.long, device=handler.device),
    )

def load_snapshot_chairman(stage: int) -> dict | None:
    # Když chceme jet vždy od nuly, snapshoty se vůbec nepoužijí
    if FORCE_START_FROM_STAGE0:
        return None

    with LOCK:
        if not RAM_SNAPSHOT_BUFFER[stage]:
            return None
        data = random.choice(RAM_SNAPSHOT_BUFFER[stage])

    formatted_data = {"robots": {}, "objects": {}}

    for rob_name, rob_data in data["robots"].items():
        formatted_data["robots"][rob_name] = {
            "pos": torch.as_tensor(rob_data["pos"], dtype=torch.float32),
            "rot": torch.as_tensor(rob_data["rot"], dtype=torch.float32),
            "dof_pos": rob_data["dof_pos"],
            "dof_vel": rob_data["dof_vel"],
        }

    for obj_name, obj_data in data["objects"].items():
        formatted_data["objects"][obj_name] = {
            "pos": torch.as_tensor(obj_data["pos"], dtype=torch.float32),
            "rot": torch.as_tensor(obj_data["rot"], dtype=torch.float32),
            "dof_pos": obj_data["dof_pos"],
            "dof_vel": obj_data["dof_vel"],
        }

    return formatted_data

def stage0_init(robot_name: str):
    if robot_name == "g1_slider":
        state = {
            "robots": {
                "g1_slider": {
                    "dof_pos": {
                        "baseslide_joint": 0.0,
                        "baseslide_joint2": -1.5,
                        "baserot_joint": 0.0,
                        #"waist_yaw_joint": 0.0,
                        #"waist_roll_joint": 0.0,
                        #"waist_pitch_joint": 0.0,
                        "left_shoulder_pitch_joint": 0.0,
                        "left_shoulder_roll_joint": 0.0,
                        "left_shoulder_yaw_joint": 0.0,
                        "left_elbow_joint": 0.0,
                        "left_wrist_roll_joint": 0.0,
                        "left_wrist_pitch_joint": 0.0,
                        "left_wrist_yaw_joint": 0.0,
                        "right_shoulder_pitch_joint": 0.0,
                        "right_shoulder_roll_joint": 0.0,
                        "right_shoulder_yaw_joint": 0.0,
                        "right_elbow_joint": 0.0,
                        "right_wrist_roll_joint": 0.0,
                        "right_wrist_pitch_joint": 0.0,
                        "right_wrist_yaw_joint": 0.0,
                        "left_hand_thumb_0_joint": 0.0,
                        "left_hand_thumb_1_joint": 0.0,
                        "left_hand_thumb_2_joint": 0.0,
                        "left_hand_middle_0_joint": 0.0,
                        "left_hand_middle_1_joint": 0.0,
                        "left_hand_index_0_joint": 0.0,
                        "left_hand_index_1_joint": 0.0,
                        "right_hand_thumb_0_joint": 0.0,
                        "right_hand_thumb_1_joint": 0.0,
                        "right_hand_thumb_2_joint": 0.0,
                        "right_hand_middle_0_joint": 0.0,
                        "right_hand_middle_1_joint": 0.0,
                        "right_hand_index_0_joint": 0.0,
                        "right_hand_index_1_joint": 0.0
                    },
                    "pos": torch.tensor([
                        0.0,
                        0.0,
                        0.8
                    ]),
                    "rot": torch.tensor([
                        1.0,
                        0.0,
                        0.0,
                        0.0
                    ])
                },
            },
            "objects": {
                "chair": {
                        "pos": torch.tensor([
                            0.0,
                            0.0,
                            0.1
                        ]),
                        "rot": torch.tensor([
                            1.0,
                            0.0,
                            0.0,
                            0.0
                        ]),
                        "dof_pos":{
                            "floor_slide_x": 0.75,
                            "floor_slide_y": 0.0,
                            "floor_rotate_z": 1.57



                        }

                    },
                "room": {
                        "pos": torch.tensor([
                            0.0,
                            0.0,
                            0.0
                        ]),
                        "rot": torch.tensor([
                            0.0,
                            0.0,
                            0.0,
                            1.0
                        ])
                }
            }
        }
    elif robot_name == "g1_with_hands":
        chair_x = random.uniform(*STAGE0_CHAIR_X_RANGE)
        chair_y = random.uniform(*STAGE0_CHAIR_Y_RANGE)
        chair_rot = random.uniform(*STAGE0_CHAIR_ROT_RANGE)
        robot_x = random.uniform(*STAGE0_ROBOT_X_RANGE)
        robot_y = random.uniform(*STAGE0_ROBOT_Y_RANGE)
        state = {
            "robots": {
                "g1_with_hands": {
                    "pos" : torch.tensor([robot_x, robot_y, 0.8]),
                    "rot" : torch.tensor([1.0,0.0,0.0,0.0]),
                    "dof_pos": {
                        "left_hip_pitch_joint": -0.1,
                        "left_hip_roll_joint": 0.0,
                        "left_hip_yaw_joint": 0.0,
                        "left_knee_joint": 0.3,
                        "left_ankle_pitch_joint": -0.2,
                        "left_ankle_roll_joint": 0.0,
                        "right_hip_pitch_joint": -0.1,
                        "right_hip_roll_joint": 0.0,
                        "right_hip_yaw_joint": 0.0,
                        "right_knee_joint": 0.3,
                        "right_ankle_pitch_joint": -0.2,
                        "right_ankle_roll_joint": 0.0,
                        "waist_yaw_joint": 0.0,
                        "waist_roll_joint": 0.0,
                        "waist_pitch_joint": 0.0,
                        "left_shoulder_pitch_joint": 0.28,
                        "left_shoulder_roll_joint": 0.35,
                        "left_shoulder_yaw_joint": 0.0,
                        "left_elbow_joint": 0.77,
                        "left_wrist_roll_joint": 0.0,
                        "left_wrist_pitch_joint": 0.0,
                        "left_wrist_yaw_joint": 0.0,
                        "right_shoulder_pitch_joint": 0.28,
                        "right_shoulder_roll_joint": -0.35,
                        "right_shoulder_yaw_joint": 0.0,
                        "right_elbow_joint": 0.77,
                        "right_wrist_roll_joint": 0.0,
                        "right_wrist_pitch_joint": 0.0,
                        "right_wrist_yaw_joint": 0.0,
                        # Left hand fingers
                        "left_hand_thumb_0_joint": 0.0,
                        "left_hand_thumb_1_joint": 0.0,
                        "left_hand_thumb_2_joint": 0.0,
                        "left_hand_middle_0_joint": 0.0,
                        "left_hand_middle_1_joint": 0.0,
                        "left_hand_index_0_joint": 0.0,
                        "left_hand_index_1_joint": 0.0,
                        # Right hand fingers
                        "right_hand_thumb_0_joint": 0.0,
                        "right_hand_thumb_1_joint": 0.0,
                        "right_hand_thumb_2_joint": 0.0,
                        "right_hand_middle_0_joint": 0.0,
                        "right_hand_middle_1_joint": 0.0,
                        "right_hand_index_0_joint": 0.0,
                        "right_hand_index_1_joint": 0.0,

                    }
                }
            },
            "objects": {
                    "chair": {
                            "pos": torch.tensor([
                                0.0,
                                0.0,
                                0.03
                            ]),
                            "rot": torch.tensor([
                                1.0,
                                0.0,
                                0.0,
                                0.0
                            ]),
                            "dof_pos":{
                                "floor_slide_x": chair_x,
                                "floor_slide_y": chair_y,
                                "floor_rotate_z": chair_rot



                            }

                        },
            },
        }

    return state

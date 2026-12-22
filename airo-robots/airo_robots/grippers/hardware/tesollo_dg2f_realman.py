"""Driver for a Tesollo Delto DG-2F-M gripper connected to the tool RS-485 port of a RealMan arm.

The DG-2F-M is a two-finger gripper with three joints per finger (6 DoF), so it does not fit the
``ParallelPositionGripper`` interface. It is driven in *Operator Mode* over Modbus RTU, with the RealMan controller acting
as Modbus master. Register addresses follow the Tesollo "Delto Gripper Control Manual (TCP/IP & Modbus)".
"""

import time
from typing import TYPE_CHECKING, Any

import numpy as np
from airo_robots.awaitable_action import AwaitableAction
from airo_typing import JointConfigurationType
from loguru import logger

if TYPE_CHECKING:
    from airo_robots.manipulators.hardware.realman import RealmanControl

_TOOL_RS485_PORT = 1  # RealMan end-effector interface board RS-485 port
_DG2F_BAUDRATE = 115200
_DG2F_MODBUS_SLAVE_ID = 1
_DG2F_PRODUCT_ID = 0x2F02

# Holding registers (read / write).
_HR_SYSTEM_BEHAVIOR = 0  # 0: stop, 1: start
_HR_POSITION_TARGETS = 7  # motor 1..20 position target, 0.1 deg
_HR_REACH_TIMES = 27  # motor 1..20 time to reach the target, ms
_HR_GRASP_ACTION = 292  # 0: release, 1: grasp
_HR_GRASP_MODE = 295
_HR_GRASP_FORCE = 296  # 0.1 N

# Input registers (read only).
_IR_PRODUCT_ID = 0
_IR_FIRMWARE_VERSION = 1
_IR_MOVING = 2  # 0: stopped, 1: moving
_IR_POSITIONS = 6  # motor 1..20 current position, 0.1 deg
_IR_CURRENTS = 26  # motor 1..20 current, mA
_IR_ERROR_CODE = 116  # 400 + number of the motor in error, 0 when ok

_MAX_REACH_TIME_MS = 30000
_MAX_GRASP_FORCE_REGISTER = 200
# Give the gripper time to start moving before "not moving" is taken to mean "done".
_MOTION_START_DELAY = 0.3


def _to_int16(value: int) -> int:
    value &= 0xFFFF
    return value - 0x10000 if value & 0x8000 else value


def _to_register_bytes(values: list[int]) -> list[int]:
    """Split signed 16-bit register values into the byte list (high byte first) the RealMan SDK expects."""
    data = []
    for value in values:
        unsigned = value & 0xFFFF
        data += [unsigned >> 8, unsigned & 0xFF]
    return data


class TesolloDG2FRealman:
    """A Tesollo DG-2F-M wired to the tool connector of a RealMan arm, driven over Modbus RTU through the arm.

    Set the gripper's switches to Operator Mode and RS485 communication (yellow LED on) before use.

    Joints are ordered by motor number. The order is assumed to follow the Tesollo URDF (``j_1_1``, ``j_1_2``,
    ``j_1_3``, ``j_2_1``, ``j_2_2``, ``j_2_3``): joints 0-2 belong to finger 1, joints 3-5 to finger 2.
    Joint positions are in radians.

    The gripper draws up to 10 A at 24 V, far more than a robot tool port can usually supply, so it should normally be
    powered by a separate 24 V supply. The tool voltage is therefore left untouched unless ``tool_voltage`` is given.

    Usage:
        robot = RealmanControl("192.168.1.18")
        gripper = TesolloDG2FRealman(robot)
        gripper.grasp(force=5.0).wait()
        gripper.release().wait()

    Args:
        robot: Connected RealMan manipulator whose tool RS-485 port the gripper is wired to.
        slave_id: Modbus slave address of the gripper (Tesollo default is 1).
        baudrate: Baudrate of the gripper's RS-485 interface (Tesollo default is 115200).
        tool_voltage: If set, the RealMan tool voltage to apply (0: 0 V, 1: 5 V, 2: 12 V, 3: 24 V).
    """

    NUM_JOINTS = 6
    GRASP_MODE_CENTER = 51  # force-based, tracks the center point between the two fingers
    GRASP_MODE_ENVELOP = 52  # force-based, the fingers wrap around the object
    MAX_GRASP_FORCE = _MAX_GRASP_FORCE_REGISTER / 10  # N

    # Joint limits from the Tesollo DG-2F URDF (dg2f_ros2), per finger: base, middle, tip joint.
    JOINT_LOWER_LIMITS = np.deg2rad([-90.0, 0.0, -90.0, -90.0, 0.0, -90.0])
    JOINT_UPPER_LIMITS = np.deg2rad([90.0, 180.0, 90.0, 90.0, 180.0, 90.0])

    def __init__(
        self,
        robot: "RealmanControl",
        slave_id: int = _DG2F_MODBUS_SLAVE_ID,
        baudrate: int = _DG2F_BAUDRATE,
        tool_voltage: int | None = None,
    ) -> None:
        self._robot_api: Any = robot.robot
        self._api: Any = robot._api
        self._slave_id = slave_id

        if tool_voltage is not None:
            self._raise_for_error(self._robot_api.rm_set_tool_voltage(tool_voltage), "rm_set_tool_voltage")
        # Timeout is in units of 100 ms.
        self._raise_for_error(self._robot_api.rm_set_modbus_mode(_TOOL_RS485_PORT, baudrate, 5), "rm_set_modbus_mode")

        product_id = self._read_input_register(_IR_PRODUCT_ID) & 0xFFFF
        firmware_version = self._read_input_register(_IR_FIRMWARE_VERSION)
        if product_id != _DG2F_PRODUCT_ID:
            logger.warning(f"Expected DG-2F product ID {_DG2F_PRODUCT_ID:#06x}, got {product_id:#06x}.")
        logger.info(f"Connected to Tesollo gripper {product_id:#06x}, firmware version {firmware_version}.")

        self._write_register(_HR_SYSTEM_BEHAVIOR, 1)
        self._grasp_mode = self.GRASP_MODE_CENTER

    @property
    def joint_positions(self) -> JointConfigurationType:
        """Current joint positions [rad]."""
        return np.deg2rad(np.array(self._read_input_registers(_IR_POSITIONS, self.NUM_JOINTS)) / 10)

    @property
    def joint_currents(self) -> np.ndarray:
        """Current drawn by each joint motor [A]."""
        return np.array(self._read_input_registers(_IR_CURRENTS, self.NUM_JOINTS)) / 1000

    @property
    def is_moving(self) -> bool:
        return self._read_input_register(_IR_MOVING) == 1

    @property
    def error_code(self) -> int:
        """0 when ok, otherwise 400 + the number of the motor in error."""
        return self._read_input_register(_IR_ERROR_CODE)

    @property
    def max_grasp_force(self) -> float:
        """Force [N] used by `grasp`, between 0 and `MAX_GRASP_FORCE`."""
        return self._read_holding_register(_HR_GRASP_FORCE) / 10

    @max_grasp_force.setter
    def max_grasp_force(self, value: float) -> None:
        register = round(float(np.clip(value, 0.0, self.MAX_GRASP_FORCE)) * 10)
        self._write_register(_HR_GRASP_FORCE, register)

    @property
    def grasp_mode(self) -> int:
        """Grasp algorithm used by `grasp`: `GRASP_MODE_CENTER` or `GRASP_MODE_ENVELOP`."""
        return self._grasp_mode

    @grasp_mode.setter
    def grasp_mode(self, value: int) -> None:
        if value not in (self.GRASP_MODE_CENTER, self.GRASP_MODE_ENVELOP):
            raise ValueError(f"Unsupported DG-2F grasp mode {value}.")
        self._grasp_mode = value

    def move_joints(self, positions: JointConfigurationType, duration: float = 1.0) -> AwaitableAction:
        """Move all joints to `positions` [rad], arriving after `duration` seconds.

        Targets outside the joint limits are clipped. The action finishes once `duration` has passed and the joints
        stopped moving, which also happens when a finger is blocked by an object.
        """
        positions = np.asarray(positions, dtype=float)
        if positions.shape != (self.NUM_JOINTS,):
            raise ValueError(f"Expected {self.NUM_JOINTS} joint positions, got shape {positions.shape}.")
        clipped = np.clip(positions, self.JOINT_LOWER_LIMITS, self.JOINT_UPPER_LIMITS)
        if not np.allclose(clipped, positions):
            logger.warning(f"Joint targets {np.rad2deg(positions)} deg clipped to the joint limits.")

        reach_time_ms = int(np.clip(round(duration * 1000), 0, _MAX_REACH_TIME_MS))
        targets = [int(v) for v in np.round(np.rad2deg(clipped) * 10)]
        self._write_registers(_HR_REACH_TIMES, [reach_time_ms] * self.NUM_JOINTS)
        self._write_registers(_HR_POSITION_TARGETS, targets)

        start = time.monotonic()
        min_duration = max(duration, _MOTION_START_DELAY)

        def move_done_condition() -> bool:
            return time.monotonic() - start >= min_duration and not self.is_moving

        return AwaitableAction(move_done_condition, default_timeout=duration + 5.0)

    def grasp(self, force: float | None = None, mode: int | None = None) -> AwaitableAction:
        """Close the fingers on an object with the gripper's built-in force-controlled grasp.

        Args:
            force: Grasp force [N], defaults to the current `max_grasp_force`.
            mode: Grasp algorithm, defaults to the current `grasp_mode`.
        """
        if mode is not None:
            self.grasp_mode = mode
        if force is not None:
            self.max_grasp_force = force
        self._write_register(_HR_GRASP_MODE, self._grasp_mode)
        self._write_register(_HR_GRASP_ACTION, 1)
        return self._wait_until_stopped_action()

    def release(self) -> AwaitableAction:
        """Open the fingers after a `grasp`."""
        self._write_register(_HR_GRASP_ACTION, 0)
        return self._wait_until_stopped_action()

    def disconnect(self) -> None:
        """Release the tool RS-485 port from Modbus mode."""
        self._raise_for_error(self._robot_api.rm_close_modbus_mode(_TOOL_RS485_PORT), "rm_close_modbus_mode")

    ####################
    # Private methods #
    ####################

    def _wait_until_stopped_action(self) -> AwaitableAction:
        start = time.monotonic()

        def stopped_condition() -> bool:
            return time.monotonic() - start >= _MOTION_START_DELAY and not self.is_moving

        return AwaitableAction(stopped_condition, default_timeout=10.0)

    def _params(self, address: int, num: int = 1) -> Any:
        return self._api.rm_peripheral_read_write_params_t(_TOOL_RS485_PORT, address, self._slave_id, num)

    def _read_input_register(self, address: int) -> int:
        error_code, value = self._robot_api.rm_read_input_registers(self._params(address))
        self._raise_for_error(error_code, "rm_read_input_registers")
        return _to_int16(int(value))

    def _read_input_registers(self, address: int, num: int) -> list[int]:
        """Read `num` (3 to 12) consecutive signed input registers in one Modbus request."""
        error_code, data = self._robot_api.rm_read_multiple_input_registers(self._params(address, num))
        self._raise_for_error(error_code, "rm_read_multiple_input_registers")
        return [_to_int16(((data[2 * i] & 0xFF) << 8) | (data[2 * i + 1] & 0xFF)) for i in range(num)]

    def _read_holding_register(self, address: int) -> int:
        error_code, value = self._robot_api.rm_read_holding_registers(self._params(address))
        self._raise_for_error(error_code, "rm_read_holding_registers")
        return _to_int16(int(value))

    def _write_register(self, address: int, value: int) -> None:
        error_code = self._robot_api.rm_write_single_register(self._params(address), value)
        self._raise_for_error(error_code, "rm_write_single_register")

    def _write_registers(self, address: int, values: list[int]) -> None:
        """Write up to 10 consecutive signed 16-bit registers in one Modbus request."""
        error_code = self._robot_api.rm_write_registers(self._params(address, len(values)), _to_register_bytes(values))
        self._raise_for_error(error_code, "rm_write_registers")

    @staticmethod
    def _raise_for_error(error_code: int, method_name: str) -> None:
        if error_code != 0:
            raise RuntimeError(f"RealMan API call {method_name} failed with error code {error_code}.")

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from airo_robots.grippers.hardware.tesollo_dg2f_realman import TesolloDG2FRealman


class FakeModbusRobot:
    """Fakes the RealMan Modbus pass-through calls with in-memory register banks."""

    def __init__(self) -> None:
        self.holding: dict[int, int] = {}
        self.input: dict[int, int] = {0: 0x2F02, 1: 10}
        self.voltage_calls: list[int] = []

    def rm_set_tool_voltage(self, voltage: int) -> int:
        self.voltage_calls.append(voltage)
        return 0

    def rm_set_modbus_mode(self, port: int, baudrate: int, timeout: int) -> int:
        return 0

    def rm_close_modbus_mode(self, port: int) -> int:
        return 0

    def rm_read_input_registers(self, params: Any) -> tuple[int, int]:
        return 0, self.input.get(params.address, 0) & 0xFFFF

    def rm_read_multiple_input_registers(self, params: Any) -> tuple[int, list[int]]:
        data = []
        for address in range(params.address, params.address + params.num):
            value = self.input.get(address, 0) & 0xFFFF
            data += [value >> 8, value & 0xFF]
        return 0, data

    def rm_read_holding_registers(self, params: Any) -> tuple[int, int]:
        return 0, self.holding.get(params.address, 0) & 0xFFFF

    def rm_write_single_register(self, params: Any, value: int) -> int:
        self.holding[params.address] = value
        return 0

    def rm_write_registers(self, params: Any, data: list[int]) -> int:
        assert params.num <= 10 and len(data) == 2 * params.num
        for i in range(params.num):
            self.holding[params.address + i] = (data[2 * i] << 8) | data[2 * i + 1]
        return 0


def _params(port: int, address: int, device: int, num: int) -> SimpleNamespace:
    return SimpleNamespace(port=port, address=address, device=device, num=num)


@pytest.fixture
def fake_robot() -> FakeModbusRobot:
    return FakeModbusRobot()


@pytest.fixture
def gripper(fake_robot: FakeModbusRobot) -> TesolloDG2FRealman:
    control = SimpleNamespace(robot=fake_robot, _api=SimpleNamespace(rm_peripheral_read_write_params_t=_params))
    return TesolloDG2FRealman(control)  # type: ignore[arg-type]


def test_init_starts_gripper_without_touching_tool_voltage(
    gripper: TesolloDG2FRealman, fake_robot: FakeModbusRobot
) -> None:
    assert fake_robot.holding[0] == 1
    assert fake_robot.voltage_calls == []


def test_joint_positions_decode_signed_tenths_of_degrees(
    gripper: TesolloDG2FRealman, fake_robot: FakeModbusRobot
) -> None:
    for i, value in enumerate([-450, 900, 0, 1, -1, 1800]):
        fake_robot.input[6 + i] = value
    expected = np.deg2rad([-45.0, 90.0, 0.0, 0.1, -0.1, 180.0])
    assert np.allclose(gripper.joint_positions, expected)


def test_move_joints_writes_reach_times_and_clipped_signed_targets(
    gripper: TesolloDG2FRealman, fake_robot: FakeModbusRobot
) -> None:
    gripper.move_joints(np.deg2rad([-30.0, 45.5, 120.0, 0.0, -10.0, 0.0]), duration=0.5)
    assert [fake_robot.holding[27 + i] for i in range(6)] == [500] * 6
    targets = [fake_robot.holding[7 + i] for i in range(6)]
    # -30 deg -> -300 as uint16; 120 deg clipped to 90; -10 deg clipped to 0.
    assert targets == [(-300) & 0xFFFF, 455, 900, 0, 0, 0]


def test_move_joints_rejects_wrong_shape(gripper: TesolloDG2FRealman) -> None:
    with pytest.raises(ValueError):
        gripper.move_joints(np.zeros(3))


def test_grasp_writes_mode_force_and_action(gripper: TesolloDG2FRealman, fake_robot: FakeModbusRobot) -> None:
    gripper.grasp(force=50.0, mode=TesolloDG2FRealman.GRASP_MODE_ENVELOP)
    assert fake_robot.holding[296] == 200  # clipped to 20 N
    assert fake_robot.holding[295] == TesolloDG2FRealman.GRASP_MODE_ENVELOP
    assert fake_robot.holding[292] == 1
    assert gripper.max_grasp_force == pytest.approx(20.0)

    gripper.release()
    assert fake_robot.holding[292] == 0


def test_api_errors_raise(gripper: TesolloDG2FRealman, fake_robot: FakeModbusRobot) -> None:
    fake_robot.rm_read_input_registers = lambda params: (-2, 0)  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="-2"):
        _ = gripper.is_moving

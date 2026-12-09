from reachy_mini.kinematics import AnalyticalKinematics
import numpy as np

def test_analytical_kinematics():
    ak = AnalyticalKinematics()
    pose = np.eye(4)
    sol = ak.ik(pose)
    assert sol is not None, "IK solution should be found"
    fk_pose = ak.fk(sol, no_iterations=10)
    assert np.allclose(fk_pose, pose, atol=1e-2), "FK should match the original pose"
    
def test_analytical_kinematics_with_yaw():
    ak = AnalyticalKinematics()
    pose = np.eye(4)
    body_yaw = np.pi / 4  # 45 degrees
    sol = ak.ik(pose, body_yaw=body_yaw)
    assert sol is not None, "IK solution should be found with body yaw"
    fk_pose = ak.fk(sol, no_iterations=10)
    assert np.allclose(fk_pose, pose, atol=1e-2), "FK should match the original pose with body yaw"

def test_fk_takes_tilted_upright_poses_as_they_are():
    """A head rolled or pitched within its range is upright: FK returns its pose."""
    from scipy.spatial.transform import Rotation as R

    ak = AnalyticalKinematics()
    for roll, pitch, yaw in ((20, 0, 0), (-20, 10, 15), (0, -25, -30), (15, 20, 40)):
        pose = np.eye(4)
        pose[:3, :3] = R.from_euler("xyz", [roll, pitch, yaw], degrees=True).as_matrix()
        sol = ak.ik(pose)
        assert sol is not None, (roll, pitch, yaw)
        fk_pose = ak.fk(sol, no_iterations=10)
        assert np.allclose(fk_pose, pose, atol=1e-2), (roll, pitch, yaw)


def test_upright_is_the_heads_z_axis_pointing_up():
    """FK's upright test, one entry of the matrix, is the Euler test it replaced."""
    from scipy.spatial.transform import Rotation as R

    rng = np.random.default_rng(3)
    for rotation in R.random(2000, random_state=rng):
        matrix = rotation.as_matrix()
        euler = rotation.as_euler("xyz", degrees=True)
        not_upright = euler[0] > 90 or euler[0] < -90 or euler[1] > 90 or euler[1] < -90
        assert (matrix[2, 2] >= 0.0) == (not not_upright)

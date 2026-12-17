"""Synthetic SAM3 and TF replay. No ROS installation or hardware needed."""
import sys
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

import numpy as np

from tasks.table_observer import FRAME, TableObserver


def cloud(height=.014, length=.098, rectangle=False, slope=0.):
    # Camera forward points down, camera y points world y, camera z points world x.
    x, y = np.meshgrid(np.linspace(-length/2, length/2, 99), np.linspace(-.037, .037, 75))
    if not rectangle:
        keep = (x <= .012) | ((x - .012)**2 + y**2 <= .037**2)
        x, y = x[keep], y[keep]
    x, y = x.ravel(), y.ravel()
    records = np.column_stack((.40 - height - y*slope, x, -y, np.zeros_like(x))).astype('<f4')
    return Obj(header=Obj(frame_id=FRAME, stamp=Obj(sec=123, nanosec=250000000)),
               fields=[Obj(name=k, datatype=7, offset=4*i, count=1) for i, k in enumerate('xyz')],
               width=len(records), height=1, is_bigendian=False, point_step=16,
               row_step=16*len(records), data=records.tobytes())


class ObserverTest(unittest.TestCase):
    def setUp(self):
        mocks = patch.dict(sys.modules, {
            'sensor_msgs.msg': Obj(PointCloud2=object),
            'rclpy.time': Obj(Time=Obj(from_msg=lambda s: s)),
            'tf2_ros': Obj(TransformException=LookupError),
        })
        mocks.start()
        self.addCleanup(mocks.stop)
        self.tf, self.node = Mock(), Mock()
        self.tf.lookup_transform.return_value = Obj(transform=Obj(
            translation=Obj(x=1., y=.5, z=.482),
            rotation=Obj(x=0., y=np.sqrt(.5), z=0., w=np.sqrt(.5))))
        self.obs = TableObserver(self.node, self.tf, .082)
        self.receive = self.node.create_subscription.call_args.args[2]

    def test_capture_tf_signed_axis_cache_and_cleanup(self):
        msg = cloud()
        self.assertIsNone(self.obs.read())
        self.receive(msg)
        self.tf.lookup_transform.assert_not_called()
        stamp, xy = self.obs.read()
        self.assertEqual(stamp, 123.25)
        np.testing.assert_allclose(xy, [1., .497], atol=.002)
        np.testing.assert_allclose(self.obs.axis, [0., 1.], atol=.01)
        self.assertEqual(self.obs.read()[0], stamp)
        self.tf.lookup_transform.assert_called_once_with('world', FRAME, msg.header.stamp)
        self.obs.close()
        self.node.destroy_subscription.assert_called_once_with(self.node.create_subscription.return_value)
        self.assertIsNone(self.obs.read())

    def test_tf_loss_clears_last_fix_without_latest_retry(self):
        self.receive(cloud())
        self.assertIsNotNone(self.obs.read())
        self.tf.lookup_transform.side_effect = LookupError('missing transform')
        self.receive(cloud())
        self.assertIsNone(self.obs.read())
        self.assertIsNone(self.obs.axis)
        self.assertEqual(self.tf.lookup_transform.call_count, 2)

    def test_only_flat_table_cover_accepted(self):
        for kwargs in [dict(height=0.), dict(height=.12), dict(length=.055),
                       dict(rectangle=True), dict(slope=.17)]:
            with self.subTest(**kwargs):
                self.receive(cloud(**kwargs))
                self.assertIsNone(self.obs.read())
                self.assertTrue(self.obs.reason)

    def test_bad_messages_never_request_tf(self):
        bad = [cloud() for _ in range(5)]
        bad[0].header.stamp = Obj(sec=0, nanosec=0)
        bad[1].header.frame_id = 'arm_a_wrist_camera_left_camera_frame'
        bad[2].fields[0].offset = 4
        bad[3].data = bad[3].data[:-1]
        bad[4].data = np.float32(np.nan).tobytes() + bad[4].data[4:]
        for msg in bad:
            self.receive(msg)
            self.assertIsNone(self.obs.read())
        self.tf.lookup_transform.assert_not_called()

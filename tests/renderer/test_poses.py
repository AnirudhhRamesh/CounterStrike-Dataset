"""Check that joint annotations retain the video's selected frames."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from renderer.poses import FRAME_HEADER, OBJECT_HEADER, read_poses, save_poses


class PoseAnnotationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.raw = self.root / 'capture.poses'
        with self.raw.open('wb') as stream:
            for index in (50, 51, 52):
                frame = np.zeros(1, FRAME_HEADER)
                frame['capture_frame_id'] = frame['camera_sequence'] = index
                frame['objects'] = 1
                frame['camera'] = np.eye(4)
                frame['viewmodel'] = [60, 1, 1000]
                stream.write(frame.tobytes())
                obj = np.zeros(1, OBJECT_HEADER)
                obj['instance_id'], obj['player_slot'], obj['count'] = 1, 2, 2
                obj['render_enabled'] = 1
                obj['model'] = b'player.vmdl\0\x9b'
                stream.write(obj.tobytes())
                bones = np.zeros((2, 8), '<f4')
                bones[:, 3] = bones[:, 7] = 1
                stream.write(bones.tobytes())

    def tearDown(self):
        self.temp.cleanup()

    def test_retains_only_selected_frames_and_their_transforms(self):
        output = self.root / 'annotations'
        save_poses(self.raw, output, [51, 52], 1, 1280, 720)
        poses = pq.read_table(output / 'poses.parquet').to_pylist()
        cameras = pq.read_table(output / 'cameras.parquet').to_pylist()
        self.assertEqual([row['frame_idx'] for row in poses], [0, 1])
        self.assertEqual([row['capture_frame_id'] for row in poses], [51, 52])
        self.assertTrue(all(row['draw_enabled'] for row in poses))
        self.assertEqual(poses[0]['model'], 'player.vmdl')
        self.assertEqual(poses[0]['bones'][0], dict(position=[0, 0, 0], rotation=[0, 0, 0, 1], scale=1))
        self.assertEqual(len(cameras), 4)
        self.assertEqual(cameras[1]['camera_kind'], 'viewmodel')
        self.assertAlmostEqual(cameras[1]['projection'][0], 3 ** .5, places=5)

    def test_reports_missing_frames(self):
        with self.assertRaisesRegex(ValueError, 'Missing skeleton samples'):
            save_poses(self.raw, self.root / 'annotations', [51, 52, 53], 1, 1280, 720)

    def test_compression_preserves_joint_float_bits(self):
        data = bytearray(self.raw.read_bytes())
        offset = FRAME_HEADER.itemsize + OBJECT_HEADER.itemsize + 2 * 32 + FRAME_HEADER.itemsize + OBJECT_HEADER.itemsize
        original = np.array([[-0.0, 12345.6789, -0.00001234, 1.234567, 0.1234567, -0.7654321, 0.3333333, 0.5555555],
                             [np.nextafter(np.float32(0), np.float32(1)), -8192.125, 0.03125, 1, -0.0, 0, 0, 1]], dtype='<f4')
        data[offset:offset + original.nbytes] = original.tobytes()
        self.raw.write_bytes(data)

        output = self.root / 'annotations'
        save_poses(self.raw, output, [51], 1, 1280, 720)
        file = pq.ParquetFile(output / 'poses.parquet')
        bones = file.read()['bones'].combine_chunks().values
        for name, expected in [('position', original[:, :3]), ('rotation', original[:, 4:]), ('scale', original[:, 3])]:
            values = bones.field(name)
            if name != 'scale':
                values = values.values
            self.assertEqual(values.to_numpy().tobytes(), expected.tobytes())

        for index in range(file.metadata.num_columns):
            column = file.metadata.row_group(0).column(index)
            self.assertEqual(column.compression, 'ZSTD')
            if column.physical_type == 'FLOAT':
                self.assertIn('BYTE_STREAM_SPLIT', column.encodings)
                self.assertNotIn('RLE_DICTIONARY', column.encodings)
            elif column.path_in_schema == 'model':
                self.assertIn('RLE_DICTIONARY', column.encodings)

    def test_reports_truncated_transforms(self):
        self.raw.write_bytes(self.raw.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, 'Truncated pose transforms'):
            list(read_poses(self.raw))

    def test_hidden_model_keeps_valid_joints_and_marks_uncomputed_joint_null(self):
        data = bytearray(self.raw.read_bytes())
        frame_bytes = FRAME_HEADER.itemsize + OBJECT_HEADER.itemsize + 2 * 32
        header = np.frombuffer(data, OBJECT_HEADER, count=1, offset=frame_bytes + FRAME_HEADER.itemsize)
        header['effects'] = 32
        joints = np.frombuffer(data, '<f4', count=16, offset=frame_bytes + FRAME_HEADER.itemsize + OBJECT_HEADER.itemsize).reshape(2, 8)
        joints[0, :] = np.nan
        self.raw.write_bytes(data)

        output = self.root / 'annotations'
        save_poses(self.raw, output, [51], 1, 1280, 720)
        pose = pq.read_table(output / 'poses.parquet').to_pylist()[0]
        self.assertTrue(pose['render_enabled'])
        self.assertFalse(pose['draw_enabled'])
        self.assertEqual(pose['bones'][0]['position'], [None, None, None])
        self.assertEqual(pose['bones'][0]['rotation'], [None, None, None, None])
        self.assertIsNone(pose['bones'][0]['scale'])
        self.assertEqual(pose['bones'][1]['position'], [0, 0, 0])

    def test_visible_model_with_uncomputed_joint_still_fails(self):
        data = bytearray(self.raw.read_bytes())
        offset = FRAME_HEADER.itemsize + OBJECT_HEADER.itemsize + 2 * 32 + FRAME_HEADER.itemsize + OBJECT_HEADER.itemsize
        np.frombuffer(data, '<f4', count=16, offset=offset)[0] = np.nan
        self.raw.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'Invalid joints in visible model player.vmdl'):
            save_poses(self.raw, self.root / 'annotations', [51], 1, 1280, 720)

    def test_uncomputed_lead_in_joints_do_not_affect_retained_frames(self):
        data = bytearray(self.raw.read_bytes())
        np.frombuffer(data, '<f4', count=16, offset=FRAME_HEADER.itemsize + OBJECT_HEADER.itemsize)[0] = np.nan
        self.raw.write_bytes(data)
        output = self.root / 'annotations'
        save_poses(self.raw, output, [51, 52], 1, 1280, 720)
        poses = pq.read_table(output / 'poses.parquet').to_pylist()
        self.assertEqual([pose['capture_frame_id'] for pose in poses], [51, 52])
        self.assertTrue(all(value is not None for pose in poses for joint in pose['bones'] for value in joint['position']))

    def test_hides_first_person_body_without_hiding_other_players(self):
        output = self.root / 'annotations'
        save_poses(self.raw, output, [51], 2, 1280, 720)
        self.assertFalse(pq.read_table(output / 'poses.parquet')['draw_enabled'][0].as_py())

    def test_carried_world_weapon_uses_its_computed_joints_despite_entity_hidden_flag(self):
        data = bytearray(self.raw.read_bytes())
        frame_bytes = FRAME_HEADER.itemsize + OBJECT_HEADER.itemsize + 2 * 32
        header = np.frombuffer(data, OBJECT_HEADER, count=1, offset=frame_bytes + FRAME_HEADER.itemsize)
        header['model'], header['effects'] = b'weapons/models/knife/weapon_knife.vmdl', 32
        self.raw.write_bytes(data)
        output = self.root / 'world'
        save_poses(self.raw, output, [51], 1, 1280, 720)
        pose = pq.read_table(output / 'poses.parquet').to_pylist()[0]
        self.assertTrue(pose['draw_enabled'])
        self.assertEqual(pose['effects'], 32)
        self.assertFalse(pose['dormant'])

        # A dormant weapon's last known pose must not reappear in the mask.
        header['dormant'] = 1
        self.raw.write_bytes(data)
        save_poses(self.raw, self.root / 'dormant', [51], 1, 1280, 720)
        self.assertFalse(pq.read_table(self.root / 'dormant/poses.parquet')['draw_enabled'][0].as_py())

    def test_uncomputed_hidden_world_weapon_stays_hidden(self):
        data = bytearray(self.raw.read_bytes())
        frame_bytes = FRAME_HEADER.itemsize + OBJECT_HEADER.itemsize + 2 * 32
        header = np.frombuffer(data, OBJECT_HEADER, count=1, offset=frame_bytes + FRAME_HEADER.itemsize)
        header['model'], header['effects'] = b'weapons/models/grenade/molotov/weapon_molotov.vmdl', 32
        joints = np.frombuffer(data, '<f4', count=16, offset=frame_bytes + FRAME_HEADER.itemsize + OBJECT_HEADER.itemsize)
        joints[0] = np.nan
        self.raw.write_bytes(data)
        output = self.root / 'annotations'
        save_poses(self.raw, output, [51], 1, 1280, 720)
        pose = pq.read_table(output / 'poses.parquet').to_pylist()[0]
        self.assertFalse(pose['draw_enabled'])
        self.assertIsNone(pose['bones'][0]['position'][0])

    def test_disabled_model_keeps_its_joints_without_hiding_visible_children(self):
        frame = np.zeros(1, FRAME_HEADER)
        frame['capture_frame_id'] = frame['camera_sequence'] = 51
        frame['objects'] = 2
        frame['camera'] = np.eye(4)
        frame['viewmodel'] = [60, 1, 1000]
        with self.raw.open('wb') as stream:
            stream.write(frame.tobytes())
            for instance, parent, visible in ((1, 0, 0), (2, 1, 1)):
                obj = np.zeros(1, OBJECT_HEADER)
                obj['instance_id'], obj['parent_instance_id'], obj['player_slot'], obj['count'] = instance, parent, 2, 1
                obj['model'], obj['render_enabled'] = b'weapon.vmdl', visible
                stream.write(obj.tobytes())
                bone = np.zeros((1, 8), '<f4')
                bone[:, 3] = bone[:, 7] = 1
                stream.write(bone.tobytes())

        output = self.root / 'annotations'
        save_poses(self.raw, output, [51], 1, 1280, 720)
        poses = pq.read_table(output / 'poses.parquet').to_pylist()
        self.assertEqual([row['render_enabled'] for row in poses], [False, True])
        self.assertEqual([row['draw_enabled'] for row in poses], [False, True])
        self.assertEqual([len(row['bones']) for row in poses], [1, 1])

    def test_first_person_weapon_under_hidden_world_parent_is_drawn(self):
        frame = np.zeros(1, FRAME_HEADER)
        frame['capture_frame_id'] = frame['camera_sequence'] = 51
        frame['objects'] = 2
        frame['camera'] = np.eye(4)
        frame['viewmodel'] = [60, 1, 1000]
        with self.raw.open('wb') as stream:
            stream.write(frame.tobytes())
            for instance, parent, first_person, effects in ((1, 0, 0, 32), (2, 1, 1, 0)):
                obj = np.zeros(1, OBJECT_HEADER)
                obj['instance_id'], obj['parent_instance_id'], obj['player_slot'], obj['count'] = instance, parent, 2, 1
                obj['model'], obj['render_enabled'], obj['viewmodel'], obj['effects'] = b'weapon.vmdl', 1, first_person, effects
                stream.write(obj.tobytes())
                bone = np.zeros((1, 8), '<f4')
                bone[:, 3] = bone[:, 7] = 1
                stream.write(bone.tobytes())

        output = self.root / 'annotations'
        save_poses(self.raw, output, [51], 2, 1280, 720)
        poses = pq.read_table(output / 'poses.parquet').to_pylist()
        self.assertEqual([row['draw_enabled'] for row in poses], [False, True])

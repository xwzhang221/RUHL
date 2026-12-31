def clean(o):
    return dict(
        vision={
            k: {f: v[f] for f in ("color", "intrinsic_matrix", "extrinsic_matrix")}
            for k, v in o["vision"].items()
            if k in ("cam_head", "cam_left_wrist", "cam_right_wrist")
        },
        instruction=o["instruction"],
        state={
            k: v
            for k, v in o["state"].items()
            if k
            in {
                a + "_" + s
                for a in ("left", "right")
                for s in ("arm_joint_state", "ee_pose", "ee_joint_state")
            }
        },
    )


def eval_one_episode_batch(TASK_ENV, model_client):
    e = TASK_ENV
    model_client.call(func_name="reset")
    while not e.is_episode_end():
        ids = list(e.get_running_env_idx_list())
        obs = e.get_obs_batch(ids)
        model_client.call(func_name="update_obs_batch", obs=[clean(o) for o in obs])
        chunks = model_client.call(func_name="get_action_batch", obs=ids)
        assert len(chunks) == len(ids)
        for j in range(len(chunks[0])):
            if e.is_episode_end():
                break
            live = list(e.get_running_env_idx_list())
            e.take_action_batch([chunks[ids.index(i)][j] for i in live], live)


def eval_one_episode(TASK_ENV, model_client):
    return eval_one_episode_batch(TASK_ENV, model_client)

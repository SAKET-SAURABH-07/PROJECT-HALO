import sys
import asyncio

sys.path.insert(0, r"F:\MINOR PROJECT\halo\app")
import main


async def test_all():
    ev_df = main.stream_manager.streams["event"]
    main.inference_engine.prefill_from_series(ev_df["water_level"].values[:47])

    print("[1] Check HTML template renders CAMELS + CWC options")
    html = open(r"F:\MINOR PROJECT\halo\app\templates\index.html", encoding="utf-8").read()
    assert "CAMELS-GB (UK Dee)" in html and "cwc_adityapur" in html and "cwc_govindpur" in html
    print("    HTML OK, len=", len(html))

    print("[2] Initial CAMELS stream")
    st0 = await main.get_status()
    print("   ", st0)
    assert st0["stream"] == "event"
    assert abs(st0["tau_p99"] - 0.0023615) < 1e-7
    assert st0["model_checkpoint"] == "checkpoint_best.pt"
    cam_mses_before = []
    for i in range(3):
        r = await main.control_replay({"action": "step"})
        m = r["payload"]["metrics"]
        cam_mses_before.append(m["mse"])
        print(f"    CAMELS step {i+1}: ts={m['timestamp']} wl={m['water_level']} mse={m['mse']:.6f} warn={m['warning_level']}")
        assert m["buffer_filled"] == 48

    print("[3] Switch to CWC Adityapur (HTTP + WS set_stream target)")
    res_sw1 = await main.control_replay({"stream": "cwc_adityapur"})
    assert res_sw1["type"] == "STATUS_UPDATE" and res_sw1["stream"] == "cwc_adityapur"
    st1 = await main.get_status()
    print("   ", st1)
    assert st1["stream"] == "cwc_adityapur"
    assert abs(st1["tau_p99"] - 0.018270) < 1e-6
    assert st1["model_checkpoint"] == "checkpoint_cwc_adityapur_finetuned.pt"
    assert st1["station_name"] == "Adityapur"
    for i in range(3):
        r = await main.control_replay({"action": "step"})
        m = r["payload"]["metrics"]
        print(f"    CWC Adityapur step {i+1}: ts={m['timestamp']} wl={m['water_level']} mse={m['mse']:.6f} warn={m['warning_level']}")
        assert m["buffer_filled"] == 48

    print("[4] Switch to CWC Jamsholaghat")
    await main.control_replay({"stream": "cwc_jamsholaghat"})
    st2 = await main.get_status()
    print("   ", st2)
    assert st2["stream"] == "cwc_jamsholaghat" and abs(st2["tau_p99"] - 0.005748) < 1e-6
    r_jam = await main.control_replay({"action": "step"})
    m_jam = r_jam["payload"]["metrics"]
    print(f"    CWC Jamsholaghat step: wl={m_jam['water_level']} mse={m_jam['mse']:.6f} warn={m_jam['warning_level']}")

    print("[5] Switch BACK to CAMELS event & confirm exact identical original behaviour")
    await main.control_replay({"stream": "event"})
    st3 = await main.get_status()
    print("   ", st3)
    assert st3["stream"] == "event"
    assert abs(st3["tau_p99"] - 0.0023615) < 1e-7
    assert st3["model_checkpoint"] == "checkpoint_best.pt"
    assert st3["station_name"] == "River Dee at Mar Lodge"
    cam_mses_after = []
    for i in range(3):
        r = await main.control_replay({"action": "step"})
        m = r["payload"]["metrics"]
        cam_mses_after.append(m["mse"])
        print(f"    CAMELS restored step {i+1}: ts={m['timestamp']} wl={m['water_level']} mse={m['mse']:.6f} warn={m['warning_level']}")
        assert m["buffer_filled"] == 48

    for a, b in zip(cam_mses_before, cam_mses_after):
        assert abs(a - b) < 1e-12, f"Mismatch after restoring CAMELS: {a} vs {b}"
    print("    Bit-exact CAMELS MSE reproducibility verified:", [round(x, 6) for x in cam_mses_after])

    print("\nALL END-TO-END DASHBOARD CHECKS PASSED!")


if __name__ == "__main__":
    asyncio.run(test_all())

import { strict as assert } from "node:assert";
import { test } from "node:test";
import { decisionStyle } from "../lib/decision";
import { useTelemetryStore, type TelemetryMessage } from "./telemetry";

test("switching robots clears telemetry and rejects late frames and socket status", () => {
  const { getState } = useTelemetryStore;
  const { robotId, selectRobot, setWsStatus, update } = getState();
  const frame: TelemetryMessage = {
    robot_id: robotId,
    ts_ns: 1,
    scene_rev: 1,
    risk: 1,
    decision: "BLOCK",
    ontology_ids: ["PHY.COLLISION"],
    skeleton: [[0, 0, 0], [1, 1, 1]],
    ee: [1, 1, 1],
    latency: {
      total_ms: 1, ingest_ms: 0, physics_ms: 0, collision_ms: 1, arbiter_ms: 0,
      urdf_fk_ms: null, tf2_ms: null, shadow_ms: null,
    },
  };
  setWsStatus(robotId, "connected");
  update(frame);
  assert.equal(getState().history.length, 1);

  selectRobot("other");
  update(frame);
  setWsStatus(robotId, "connected");
  const next = getState();
  assert.equal(next.wsStatus, "disconnected");
  assert.equal(next.decision, "WAITING");
  assert.notEqual(decisionStyle(next.decision).hex, decisionStyle("PASS").hex);
  assert.equal(next.ee, null);
  assert.equal(next.latencyBreakdown, null);
  assert.deepEqual(next.skeleton, []);
  assert.deepEqual(next.ontologyIds, []);
  assert.deepEqual(next.history, []);
  assert.deepEqual(next.latencyHistory, []);

  update({ ...frame, robot_id: "other", decision: "PASS", risk: 0, ontology_ids: [] });
  assert.equal(getState().decision, "PASS");
  assert.equal(getState().history.length, 1);
});

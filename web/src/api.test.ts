import { afterEach, describe, expect, it, vi } from "vitest";
import { secondsLabel, studio } from "./api";

describe("secondsLabel", () => {
  it("formats zero and fractional seconds", () => {
    expect(secondsLabel(0)).toBe("00:00.00");
    expect(secondsLabel(12.34)).toBe("00:12.34");
    expect(secondsLabel(3661.5)).toBe("01:01:01.50");
  });

  it("handles null, undefined, and NaN", () => {
    expect(secondsLabel(null)).toBe("—");
    expect(secondsLabel(undefined)).toBe("—");
    expect(secondsLabel(Number.NaN)).toBe("—");
  });
});


describe("local mutation admission", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("sends the guard header on JSON, bodyless and multipart POSTs but not GETs", async () => {
    const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) =>
      new Response(JSON.stringify({}), {status: 200}));
    vi.stubGlobal("fetch", fetchMock);
    await studio.health();
    await studio.inspect({kind: "path", value: "/example.webm"});
    await studio.cancel("id");
    await studio.upload(new File(["media"], "clip.webm"));
    const calls = fetchMock.mock.calls.map(([, init]) => new Headers(init?.headers));
    expect(calls[0].has("X-Nemovox-Request")).toBe(false);
    for (const h of calls.slice(1)) expect(h.get("X-Nemovox-Request")).toBe("1");
    expect(calls[1].get("Content-Type")).toBe("application/json");
    expect(calls[3].has("Content-Type")).toBe(false); // browser sets multipart boundary
  });
});

from platform_b import *

with closing(login()) as c:
    for j in range(50):
        counts = check(c)
        if counts["completed"] == 61:
            print("complete", int(time.time() - store()["start"]), "s")
            save(elapsed=int(time.time() - store()["start"]))
            break
        if counts["failed"] and not (counts["pending"] or counts["processing"] or counts["finalizing"]):
            retries = store().get("retries", {})
            for pid, item in json.loads((ROOT / "B-coverage.json").read_text()).items():
                if item["parse_status"] == "failed" and retries.get(pid, 0) < 2:
                    retries[pid] = retries.get(pid, 0) + 1
                    call(c, "POST", "knowledge/" + store()["files"][pid] + "/reparse")
                    save(retries=retries)
                    print("Requeued", pid, flush=True)
            if max(retries.values(), default=0) >= 2 and j > 45:
                break
        time.sleep(15)

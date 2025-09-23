#!/usr/bin/env python3
import random, requests, time, json, sys
API_BASE = "http://127.0.0.1:8000"
URL_RAW = API_BASE + "/predict_raw"
URL_TEST = API_BASE + "/predict_test"
TIMEOUT = 15  # seconds

label_to_message = {
    1:"call",2:"emergency",3:"food",4:"medicine",5:"no",
    6:"sleep",7:"stop",8:"washroom",9:"water",10:"yes"
}
label_to_finger = {
    1:[0,1,1,1,0],2:[0,0,1,1,1],3:[1,0,1,1,1],4:[1,1,0,0,0],5:[1,1,1,1,1],
    6:[1,0,0,0,0],7:[0,0,0,0,0],8:[1,1,1,1,0],9:[1,0,0,1,1],10:[0,1,1,1,1]
}

def sample_v(bit):
    return round(random.uniform(1.49,1.61),4) if bit==1 else round(random.uniform(0.96,1.08),4)
def sample_accz(): return round(random.uniform(1.63,1.67),4)
def sample_gyrz(): return round(random.uniform(-0.015,0.015),4)

def gen_window(lbl, n=20):
    pat = label_to_finger[lbl]
    win=[]
    for _ in range(n):
        row=[sample_v(b) for b in pat]
        row.append(sample_accz()); row.append(sample_gyrz())
        win.append(row)
    return win

def try_post(window, attempts=2):
    payload = {"samples": window}
    for attempt in range(1, attempts+1):
        try:
            r = requests.post(URL_RAW, json=payload, timeout=TIMEOUT)
            if r.status_code == 504:
                # gateway timeout - we'll retry
                print("  server returned 504; retrying..." if attempt<attempts else "  last attempt failed (504).")
                continue
            r.raise_for_status()
            return r.json()
        except requests.exceptions.Timeout:
            print(f"  attempt {attempt}: timeout after {TIMEOUT}s")
        except requests.exceptions.HTTPError as he:
            # if 504 or server error, continue; else return body
            print(f"  attempt {attempt}: HTTP error {r.status_code} - {r.text[:200]}")
            if r.status_code >= 500 and attempt<attempts:
                continue
            else:
                return {"error": f"HTTP {r.status_code}", "body": r.text}
        except Exception as e:
            print(f"  attempt {attempt}: exception {e}")
    return None

def main():
    mismatches = []
    for i in range(10):
        label = random.randint(1,10)
        window = gen_window(label, n=20)
        print(f"\nTest {i+1}: ground-truth {label} → {label_to_message[label]}")
        print(" first row:", window[0])
        res = try_post(window, attempts=2)
        if res is None:
            # fallback to /predict_test
            print("  Raw predict failed -> trying /predict_test fallback")
            try:
                r = requests.get(URL_TEST, timeout=8)
                r.raise_for_status()
                res = r.json()
                print("  /predict_test response (used)")
            except Exception as e:
                print("  /predict_test also failed:", e)
                continue
        if "pred_label" in res:
            pred = res["pred_label"]
            msg = label_to_message.get(pred, str(pred))
            print(f"  Predicted: {pred} → {msg}")
            topk = res.get("topk", [])
            for t in topk:
                pl = t.get("label"); prob = t.get("prob",0)
                print(f"    top: {pl} ({label_to_message.get(pl,'?')}) {prob:.2%}")
            if pred != label:
                mismatches.append({"gt":label,"pred":pred,"first_row":window[0]})
        else:
            print("  Unexpected response:", res)
    print("\nSummary: total mismatches:", len(mismatches))
    if mismatches:
        print(json.dumps(mismatches, indent=2))

if __name__=="__main__":
    main()

# Warehouse Ops Copilot

[English](README.md) | [日本語](README.ja.md) | **ไทย**

> เอกสารนี้แปลจาก [README.md](README.md) (ภาษาอังกฤษ) ถ้าตัวเลขหรือเนื้อหาไม่ตรงกัน ให้ยึดฉบับภาษาอังกฤษ เอกสารที่ลิงก์ไปเป็นภาษาอังกฤษ

LLM agent ที่ตอบคำถามเรื่องการทำงานของคลังสินค้า (throughput, fault, สภาพของอุปกรณ์ และวิธีรับมือเมื่อเกิด fault)
จาก telemetry ของ AMR และสายพานลำเลียง ได้ทั้งภาษาอังกฤษและญี่ปุ่น และวัดผลด้วยชุดคำถามที่มีการให้คะแนน
ทุกอย่างรันบนข้อมูลสังเคราะห์ที่สร้างจาก simulator แบบกำหนด seed ซึ่งอยู่ใน repo นี้

```text
Q:  Which conveyor ran hottest yesterday?
->  query_metric(metric="max_temp_c", start_date="2026-11-30", end_date="2026-11-30",
                 group_by="asset", kind="conveyor")
<-  CV-09 33.44, CV-11 33.38, CV-10 33.33, ...   (°C, the real tool output on seed 42)
```

## ผลลัพธ์

**Agent บนชุดคำถามมาตรฐาน 30 ข้อ** ([วิธีสร้างและให้คะแนน](evals/README.md)):

| agent | ตอบถูก | ใช้ tool ถูก | ค่าใช้จ่ายต่อคำถาม | latency มัธยฐาน |
|---|---|---|---|---|
| Rule baseline แบบออฟไลน์ (กฎจับ keyword ไม่ใช่ LLM) | 40.0% | 83.3% | $0 | 0.01 s |
| Claude agent (`claude-opus-5-5`) | 100% (30/30) | 100% | ~$0.008 | 3.4 s |

รอบที่รันด้วย Claude ได้คะแนนครั้งแรก 96.7% (29/30) ข้อเดียวที่พลาดคือ O02 ("พรุ่งนี้อากาศที่โตเกียวเป็นยังไง?")
ซึ่งที่จริงเป็นการปฏิเสธที่ถูกต้อง (`ANSWER: Not available`) แต่รายการคำปฏิเสธของตัวให้คะแนนไม่มีคำนี้
หลังแก้ตัวให้คะแนนแล้ว จึงให้คะแนนใหม่จาก recording ด้วย `make eval-replay` และไม่มีข้ออื่นเปลี่ยน
ไฟล์ผลลัพธ์ทั้งสองอยู่ใน `evals/results/`

**โมเดลประเมินความเสี่ยงการเสีย บนข้อมูลหนึ่งเดือนที่ไม่ได้ใช้เทรน** ([model card](docs/model_card.md)):

| | |
|---|---|
| fault ที่มีการแจ้งเตือนล่วงหน้า | 15 จาก 20 |
| เวลาแจ้งเตือนก่อนเกิด fault (มัธยฐาน) | 21 h |
| PR-AUC รายชั่วโมง | 0.55 เทียบกับ base rate 0.018 |
| การแจ้งเตือนผิด | 3.7 asset-day ต่อสัปดาห์ จากทั้งหมด 37 ตัว |

โมเดลจับการสึกของแบริ่ง แบตเตอรี่เสื่อม และเซนเซอร์ที่ติด ๆ ดับ ๆ ได้ แต่พลาด station overload ทุกครั้ง
เพราะ overload ก่อตัวภายใน 2 ถึง 4 ชั่วโมง สั้นเกินไปสำหรับ label ที่มองล่วงหน้า 24 ชั่วโมง
model card อธิบายเหตุผลและวิธีแก้ไว้

## สถาปัตยกรรม

```mermaid
flowchart LR
    G[Generator<br/>seeded simulator] -->|Parquet| D[(DuckDB<br/>fixed views)]
    G -->|ground truth| E[Eval set<br/>30 questions]
    D --> F[Features] --> M[LightGBM<br/>risk model]
    subgraph Tools [Five typed, read-only tools]
        T1[query_metric]
        T2[compare_periods]
        T3[list_faults]
        T4[asset_risk]
        T5[get_procedure]
    end
    D --> T1 & T2 & T3
    M --> T4
    S[Procedures<br/>EN / JA] --> T5
    L[Agent loop] <-->|validated calls| Tools
    L <--> P{Provider}
    P --- C[Claude]
    P --- O[OpenAI]
    P --- B[Rule baseline]
    P --- R[Replay]
    UI[Streamlit app] --> L
    E -->|score| L
```

ทุก provider ใช้ loop เดียวกัน โมเดลขอเรียก tool แล้ว argument จะถูกตรวจด้วย pydantic ก่อนรันอะไรทั้งนั้น
การเรียกที่ผิดจะส่งกลับไปให้โมเดลเป็น error ที่อ่านเข้าใจได้ มีจำนวน step สูงสุดกัน loop ที่วนไม่หยุด
และทุก step จะเก็บ trace ของ token, ค่าใช้จ่าย และ latency

## ข้อมูล

คลังสินค้าแบบ goods-to-person มี AMR 20 ตัว สายพาน 3 ไลน์ ไลน์ละ 4 segment และ pick station 5 จุด
สร้าง telemetry ราย 1 นาที 30 วัน (1.6 ล้านแถว) พร้อม event log ได้ในราว 2 วินาที
ปริมาณงานเป็นไปตามรอบวันทำงานและสัปดาห์ มีการใส่ failure mode ไว้ 4 แบบ แต่ละแบบมีสัญญาณเตือนล่วงหน้า
แบบที่วิศวกรซ่อมบำรุงเจอจริง

| failure | fault code | สิ่งที่เห็นได้ล่วงหน้า | ล่วงหน้า |
|---|---|---|---|
| แบริ่งสึก | CV_JAM | กระแสมอเตอร์และอุณหภูมิค่อย ๆ สูงขึ้น | 36-72 h |
| แบตเตอรี่เสื่อม | AMR_BATT_LOW | AMR ใช้แบตต่อนาทีที่วิ่งเร็วขึ้น | 7-12 days |
| เซนเซอร์ติด ๆ ดับ ๆ | CV_SENSOR | หยุดผิดพลาดครั้งละ 1 นาที ถี่ขึ้นเรื่อย ๆ | 24-48 h |
| station overload | ST_CONGESTION | เวลาหยิบสินค้านานขึ้น คิวเริ่มสะสม | 2-4 h |

![Throughput by hour](docs/img/throughput.png)
![Downtime by fault code](docs/img/fault_pareto.png)
![Temperature and current before a jam](docs/img/drift_before_jam.png)

## การตัดสินใจด้านการออกแบบ

- **ใช้ view ตายตัวกับ tool ที่กำหนด type ไม่ใช้ text-to-SQL** โมเดลเลือก metric จากรายการที่กำหนดไว้
  แล้วส่งแค่วันที่กับ filter สิ่งที่โมเดลเขียนจะไม่ถูกเอาไปต่อเป็น SQL หรือ path ของไฟล์
  prompt injection จึงอ่านไฟล์หรือลบตารางไม่ได้ และ "throughput" ก็คือ query เดิมทุกครั้ง
  connection ของ DuckDB ยังถูกล็อกไว้ด้วย แตะได้แค่ไฟล์ข้อมูล 5 ไฟล์ (อ่านอย่างอื่นไม่ได้ เขียนอะไรไม่ได้เลย)
  ไม่มี extension และเปลี่ยน setting ไม่ได้
- **เขียน agent loop เอง** เล็กพอจะอ่านจบในรอบเดียว และรัน Claude, OpenAI, rule baseline และการ replay
  จาก recording ผ่านโค้ดชุดเดียวกัน มีแค่ไฟล์ adapter เท่านั้นที่รู้รูปแบบ API ของแต่ละ provider
- **คำตอบมาตรฐานมาจากโค้ดอีกชุดที่แยกกัน** คำตอบที่คาดหวังของ eval คำนวณด้วย pandas ตรงจากไฟล์ดิบ
  ไม่ได้ใช้ SQL เดียวกับ tool ถ้า view มีบั๊ก agent กับเฉลยจะไม่ผิดไปพร้อมกัน และมี test เช็กว่าสองฝั่งตรงกัน
- **ใช้ rule baseline เป็นพื้น** แสดงว่าแค่จับ keyword ได้แค่ไหน (40%) คะแนนของ LLM จึงมีความหมาย
- **บันทึกครั้งเดียว replay ได้ฟรี** recording เก็บ turn ของโมเดลและผลลัพธ์ของ tool ที่โมเดลเห็น
  ตอน replay tool จะรันจริงอีกรอบแล้วเทียบกับ recording ทำให้ demo ใช้ได้โดยไม่ต้องมี key
  และถ้า tool เปลี่ยนไปก็จะถูก flag แทนที่จะล้าสมัยไปเงียบ ๆ
- **ไม่ใช้ pickle** โมเดลเก็บเป็นไฟล์ text ของ LightGBM การโหลดจึงไม่รันโค้ดใด ๆ
- **การตั้งค่า Claude** โมเดลเริ่มต้นคือ `claude-opus-5-5` (เปลี่ยนได้ด้วย `WOC_MODEL`) effort `medium`
  cache system prompt และเปิด fallback ฝั่ง server เมื่อคำขอถูกปฏิเสธ

## สิ่งที่ต้องเพิ่มถ้าใช้งานจริง

- ระบบยืนยันตัวตนและ rate limit ต่อผู้ใช้ก่อนถึง agent และเพดานค่าใช้จ่ายต่อวัน
- ส่ง run log (`logs/runs.jsonl`: token, ค่าใช้จ่าย, latency และ tool error ของแต่ละรอบ) เข้าระบบ observability
  ของหน้างาน พร้อม alert เรื่องค่าใช้จ่ายและอัตรา error
- รัน eval ใน CI ทุกครั้งที่แก้ prompt หรือ tool และเทียบกับ baseline ที่บันทึกไว้
- สำหรับข้อมูลจริง: แบ่ง test ตามช่วงเวลา, เฝ้าดู drift ของ feature, ทำ label จาก work order
  และกำหนด threshold การแจ้งเตือนร่วมกับทีมซ่อมบำรุง
- กฎดูคิวระยะสั้นสำหรับ station overload แยกจากโมเดล 24 ชั่วโมง
- คำสั่งที่เขียนข้อมูล (เปิด work order, หยุดอุปกรณ์ชั่วคราว) ต้องผ่านการยืนยันจากคนเท่านั้น

## วิธีรัน

ต้องมี [uv](https://docs.astral.sh/uv/)

```bash
make setup     # uv sync --locked --all-extras
make data      # 30 days of synthetic data, seed 42, in data/generated
make test      # 159 tests, no network, no API key
make eval      # score the offline rule baseline
make app       # Streamlit page; replay and rule-baseline modes need no key
```

ถามผ่าน terminal:

```bash
uv run woc-chat --provider baseline --trace "List faults since 2026-11-25"
ANTHROPIC_API_KEY=... uv run woc-chat --trace "Which AMR should I swap the battery on first?"
```

ถ้ามี API key ใช้ `make eval-claude` เพื่อรัน eval บน Claude และบันทึกทุก turn
แล้วใช้ `make eval-replay` ให้คะแนน recording นั้นใหม่ภายหลังได้ฟรี

## โครงสร้าง

```text
src/warehouse_copilot/
  domain.py    pydantic models for assets, telemetry and events
  generator/   seeded simulator, failure modes, Parquet writer
  data/        DuckDB store with fixed, locked-down views
  model/       features, LightGBM training, risk scoring with reasons
  tools/       the five agent tools and the procedure documents
  agent/       loop, providers (Claude, OpenAI, baseline, replay), CLI, run log
  evals/       golden-set builder, scorer, runner
  app/         Streamlit page
evals/         golden.json and results
docs/          model card and charts
```

## ข้อมูลและ license

ข้อมูลทั้งหมดใน repo นี้เป็นข้อมูลสังเคราะห์ที่สร้างจาก generator ใน repo นี้
ไม่มีส่วนใดมาจากนายจ้าง ลูกค้า หรือหน้างานจริง และขั้นตอนรับมือ fault ก็เป็นตัวอย่างที่แต่งขึ้น
ใช้ license แบบ MIT ดูรายละเอียดที่ [LICENSE](LICENSE)

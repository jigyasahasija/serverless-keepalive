### Azure Functions 2019 Trace
An app is a unit of deployment that consists of one or more functions. 

`app_memory.parquet`: Statistics about memory allocated for a particular app (group of functions)

```text
+-------------------------+--------+-----------------------------------------------------------------+
| Column                  | Type   | Meaning                                                         |
+-------------------------+--------+-----------------------------------------------------------------+
| HashOwner               | string | Hashed id of the app's owner                                    |
| HashApp                 | string | Hashed id of the app                                            |
| SampleCount             | int64  | Number of samples used for the average                          |
| AverageAllocatedMb      | int64  | Average allocated memory over all samples that day, in MB       |
| AverageAllocatedMb_pctN | int64  | N-th percentile of the per-minute average allocated memory that |
|                         |        | day, in MB. N is 1, 5, 25, 50, 75, 95, 99 or 100                |
| day                     | int64  | Day of the trace, 0 to 11 (the last two days have no memory     |
|                         |        | file)                                                           |
+-------------------------+--------+-----------------------------------------------------------------+
```

Notes:
- The memory value is committed memory (total virtual memory allocated), not physical memory.
- Measurements are only taken every 5 seconds while the app has a worker process running.
- Average values are the mean of these 5-second measurements.
- Pct columns use per-minute summaries

`function_durations.parquet`: Statistics about function execution durations.

```text
+----------------------+--------+----------------------------------------------------------------+
| Column               | Type   | Meaning                                                        |
+----------------------+--------+----------------------------------------------------------------+
| HashOwner            | string | Hashed id of the app's owner                                   |
| HashApp              | string | Hashed id of the app                                           |
| HashFunction         | string | Hashed id of the function within the app                       |
| Average              | int64  | Average execution time over all invocations that day, in ms    |
| Count                | int64  | Number of executions used for the average                      |
| Minimum              | double | Shortest execution time that day, in ms                        |
| Maximum              | double | Longest execution time that day, in ms                         |
| percentile_Average_N | int64  | N-th percentile of the 30-second average execution times that  |
|                      |        | day, weighted by invocations, in ms. N is 0, 1, 25, 50, 75, 99 |
|                      |        | or 100                                                         |
| day                  | int64  | Day of the trace, 0 to 13                                      |
+----------------------+--------+----------------------------------------------------------------+
```

Notes:
- Count is the number of executions per specific day.
- Avg is execution time in ms on average that day

`functions.parquet`: Information about the function itself and its trigger (http, timer, queue, etc.)

```text
+--------------+--------+------------------------------------------------------------------+
| Column       | Type   | Meaning                                                          |
+--------------+--------+------------------------------------------------------------------+
| HashOwner    | string | Hashed id of the app's owner                                     |
| HashApp      | string | Hashed id of the app                                             |
| HashFunction | string | Hashed id of the function within the app                         |
| Trigger      | string | One of http, timer, event, queue, storage, orchestration, others |
| func         | int32  | Integer id of the function, numbered by first appearance; the    |
|              |        | key that invocations.parquet uses                                |
| day          | int64  | Day file the row comes from, 0 to 13; a function has one row per |
|              |        | day it appears in                                                |
+--------------+--------+------------------------------------------------------------------+
```

`invocations.parquet`: The number of invocations per minute, where minute is 0-indexed from the start of the 14 days.

```text
+--------+-------+----------------------------------------------------------------+
| Column | Type  | Meaning                                                        |
+--------+-------+----------------------------------------------------------------+
| func   | int32 | Integer id of the function, as in functions.parquet            |
| minute | int32 | Minute of the trace, 0 to 20,159                               |
| count  | int32 | Invocations of that function in that minute; minutes with none |
|        |       | have no row                                                    |
+--------+-------+----------------------------------------------------------------+
```

### Huawei Function Traces
There are 5 regional datasets, R1-R5.
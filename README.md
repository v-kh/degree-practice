Дла запуска необходимо установить:
- Node.js
- python 3.15

Запуск backend:

1) Необходимо проинициализировать виртуальное окружение. Выполнить в директории `backend`:

```powershell
py -m venv .venv
```

2) В папке `backend` создан файл `requirements.txt`. Необходимо установить зависимости из данного файла. Выполнить в директории `backend`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

3) Команда для запуска сервера (из директории /backend):

```powershell
.\.venv\Scripts\python.exe main.py runserver
```

4) Запуск бенчмарков:

```powershell
.venv\Scripts\python.exe .\backend\benchmark.py --region Albany --product-type conventional --output-dir .\benchmark_results
```

5) Запуск unit тестов:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s unit_tests -v
```

Запуск frontend:

1) В первую очередь необходимо установить зависимости из package.json. В директории `frontend` необходимо выполнить:

```powershell
npm install
```

2) После установки зависимостей запустить frontend можно из директории `frontend` командой:

```powershell
npm run dev
```

При первом запуске frontend может появиться ошибка прав доступа, в PowerShell следует выполнить:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Дла запуска необходимо установить:
- Node.js
- python 3.15

При запуске frontend может появиться ошибка прав доступа, в PowerShell следует выполнить:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Команда для запуска сервера (из директории /backend):

```powershell
.\.venv\Scripts\python.exe manage.py runserver
```

`GET http://127.0.0.1:8000/hello` возвращает строку `Hello world!` в качестве ответа.

Команда для запуска клиентской части (из директории /frontend):

```powershell
npm run dev
```

def read_commands():
    while True:
        cmd = input("> ")
        if cmd in ["quit", "exit", "q"]:
            break
        print("unknown command:", cmd)

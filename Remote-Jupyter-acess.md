This Wiki page introduces how to open a Jupyter notebook on a remote machine to have an easy and interactive interface for prototyping your algorithms. 

# Setup Jupyter on remote machine
```bash 
jupyter notebook password
>>> Enter password:
```
```bash 
jupyter lab --port=9000 --no-browser &
```
# Setup the local machine

```bash 
ssh -N -f -L 8888:localhost:9000 fergus@funkyserver
```
Then access it from your browser.



# Pinned: :latest moves underneath us and makes builds unreproducible.
FROM projectmonai/monailabel@sha256:3ca7b83823a8cef2b51fce9e3576551771b8636776fc78580f1df09fb59786b0

ENV APP_HOME /opt/monai

# RUN git clone https://github.com/nadeemlab/ImPartial.git $APP_HOME

# Dependencies first so code changes don't invalidate (and re-push) the large pip layers.
COPY ./requirements.txt $APP_HOME/requirements.txt
RUN pip install --upgrade setuptools
RUN pip install -r $APP_HOME/requirements.txt

COPY impartial/ $APP_HOME/impartial/
COPY ./setup.py $APP_HOME/setup.py
COPY ./README.md $APP_HOME/README.md
RUN pip install $APP_HOME

COPY monailabel-app/ $APP_HOME/monailabel-app/

WORKDIR $APP_HOME/monailabel-app

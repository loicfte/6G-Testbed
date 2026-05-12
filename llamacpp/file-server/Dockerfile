# Python's http.server extended to include a file upload : https://pypi.org/project/uploadserver/
#
# docker build -t file-server
#
# docker run -v ./:/data -p 8091:8091 file-server
# After the server starts, the upload page is at /upload.
# If the server is running at http://localhost:8091/ go to http://localhost:8091/upload .

FROM python:3-alpine

RUN mkdir /data \
   && pip3 install uploadserver
#VOLUME /data
EXPOSE 8091
WORKDIR /data

CMD ["python3", "-m", "uploadserver", "--allow-replace", "8091"]

